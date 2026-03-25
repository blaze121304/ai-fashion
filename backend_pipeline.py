"""
backend_pipeline.py
====================
가상 피팅 파이프라인 백엔드

Stage 1 : SAM2     — clothes_img → 흑백 마스크 이미지 생성
Stage 2 : ComfyUI  — person_img + clothes_img + mask_img → 피팅 결과 이미지

진입점  : process_virtual_fitting(person_img, clothes_img) -> PIL.Image
하드웨어: RTX 3090 Ti (VRAM 24GB) — float16 풀 활용, 고해상도 최적화
"""

import io
import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# ─────────────────────────────────────────────────────────────────────────────
# 로거 설정
# ─────────────────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)

# ─────────────────────────────────────────────────────────────────────────────
# 설정 상수
# ─────────────────────────────────────────────────────────────────────────────
COMFYUI_HOST          = "127.0.0.1"
COMFYUI_PORT          = 8188
COMFYUI_URL           = f"http://{COMFYUI_HOST}:{COMFYUI_PORT}"
WORKFLOW_PATH         = Path(__file__).parent / "workflow_api.json"

# SAM2 모델 경로 — checkpoints/ 에 .pt 파일 다운로드 후 지정
SAM2_CHECKPOINT       = "checkpoints/sam2.1_hiera_large.pt"
SAM2_CONFIG           = "configs/sam2.1/sam2.1_hiera_l.yaml"

# RTX 3090 Ti: VRAM 24GB → float16 전체 활용, 고해상도 가능
DEVICE                = "cuda" if torch.cuda.is_available() else "cpu"
SAM2_DTYPE            = torch.float16

COMFYUI_POLL_INTERVAL = 2    # 폴링 간격 (초)
COMFYUI_TIMEOUT       = 300  # 최대 대기 시간 (초)


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 : SAM2 옷 마스킹
# ─────────────────────────────────────────────────────────────────────────────

def mask_clothes_with_sam2(clothes_img: Image.Image) -> Image.Image:
    """
    SAM2 ImagePredictor로 의류 이미지의 옷 영역 마스크를 생성합니다.

    전략:
        - 이미지 중심점을 foreground 포인트로 지정 (의류가 화면 중앙에 있다고 가정)
        - multimask_output=True 로 복수 후보 생성 → confidence 최고 마스크 선택
        - 최종 반환: 흰색(255) = 옷 영역, 검정(0) = 배경인 8-bit 그레이스케일 PIL Image

    Hardware note:
        RTX 3090 Ti (24GB) → float16, CUDA 풀 활용

    Args:
        clothes_img: 의류 원본 PIL Image (RGB 또는 RGBA)

    Returns:
        흑백 마스크 PIL Image ("L" mode)

    Raises:
        ImportError:  sam2 패키지 미설치
        RuntimeError: 유효한 마스크를 생성하지 못한 경우
    """
    try:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except ImportError as exc:
        raise ImportError(
            "sam2 패키지가 설치되지 않았습니다.\n"
            "  pip install git+https://github.com/facebookresearch/segment-anything-2.git"
        ) from exc

    logger.info(f"[Stage 1] SAM2 마스킹 시작 — device={DEVICE}, dtype={SAM2_DTYPE}")

    # 모델 로드
    sam2_model = build_sam2(
        SAM2_CONFIG,
        SAM2_CHECKPOINT,
        device=DEVICE,
        apply_postprocessing=False,
    )
    # RTX 3090 Ti: float16으로 VRAM 절약 없이도 속도 이득
    sam2_model = sam2_model.to(SAM2_DTYPE)
    predictor  = SAM2ImagePredictor(sam2_model)

    # PIL → numpy uint8 RGB
    img_rgb = np.array(clothes_img.convert("RGB"))
    predictor.set_image(img_rgb)

    # 이미지 중심점을 foreground 포인트로 사용
    h, w = img_rgb.shape[:2]
    input_point = np.array([[w // 2, h // 2]])
    input_label = np.array([1])   # 1 = foreground

    with torch.autocast(device_type="cuda", dtype=SAM2_DTYPE, enabled=(DEVICE == "cuda")):
        masks, scores, _ = predictor.predict(
            point_coords=input_point,
            point_labels=input_label,
            multimask_output=True,
        )

    if masks is None or len(masks) == 0:
        raise RuntimeError(
            "SAM2가 유효한 마스크를 생성하지 못했습니다. "
            "입력 이미지에 의류가 중앙에 위치하는지 확인하세요."
        )

    # 가장 높은 confidence 마스크 선택
    best_idx  = int(np.argmax(scores))
    best_mask = masks[best_idx]           # bool ndarray (H, W)

    coverage  = best_mask.sum() / best_mask.size * 100
    logger.info(
        f"[Stage 1] 마스킹 완료 — "
        f"coverage={coverage:.1f}%, score={scores[best_idx]:.4f}"
    )

    # bool → 8-bit 그레이스케일 PIL Image (흰=옷, 검=배경)
    mask_img = Image.fromarray((best_mask * 255).astype(np.uint8), mode="L")
    return mask_img


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 : ComfyUI API 연동
# ─────────────────────────────────────────────────────────────────────────────

def _http_post_json(endpoint: str, payload: dict) -> dict:
    """ComfyUI REST JSON POST."""
    url  = f"{COMFYUI_URL}/{endpoint.lstrip('/')}"
    body = json.dumps(payload).encode()
    req  = urllib.request.Request(
        url, data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read())


def _http_get(endpoint: str) -> dict:
    """ComfyUI REST GET."""
    url = f"{COMFYUI_URL}/{endpoint.lstrip('/')}"
    with urllib.request.urlopen(url, timeout=30) as resp:
        return json.loads(resp.read())


def _upload_image(img: Image.Image, filename: str) -> str:
    """
    PIL Image를 ComfyUI /upload/image 엔드포인트에 멀티파트 POST로 업로드합니다.

    Returns:
        ComfyUI가 반환한 서버 측 파일명 (워크플로우 nodes inputs["image"] 에 삽입)
    """
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    boundary  = uuid.uuid4().hex
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'
        f"Content-Type: image/png\r\n\r\n"
    ).encode() + img_bytes + f"\r\n--{boundary}--\r\n".encode()

    req = urllib.request.Request(
        f"{COMFYUI_URL}/upload/image",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        result = json.loads(resp.read())

    server_name = result["name"]
    logger.info(f"[Stage 2] 업로드 완료: {filename} → '{server_name}'")
    return server_name


def _inject_images(
    workflow    : dict,
    person_name : str,
    clothes_name: str,
    mask_name   : str,
) -> dict:
    """
    workflow_api.json 딥카피 후 LoadImage 노드에 실제 파일명을 주입합니다.

    workflow_api.json 노드 ID 규칙 (변경 시 여기만 수정):
        "1" → person  LoadImage
        "2" → clothes LoadImage
        "3" → mask    LoadImage
    """
    wf = json.loads(json.dumps(workflow))   # deep copy
    wf["1"]["inputs"]["image"] = person_name
    wf["2"]["inputs"]["image"] = clothes_name
    wf["3"]["inputs"]["image"] = mask_name
    return wf


def _queue_prompt(workflow: dict) -> str:
    """워크플로우를 ComfyUI 큐에 등록하고 prompt_id를 반환합니다."""
    client_id = uuid.uuid4().hex
    payload   = {"prompt": workflow, "client_id": client_id}
    resp      = _http_post_json("/prompt", payload)
    prompt_id = resp["prompt_id"]
    logger.info(f"[Stage 2] 워크플로우 등록 완료 — prompt_id={prompt_id}")
    return prompt_id


def _poll_result(prompt_id: str) -> Image.Image:
    """
    /history/{prompt_id} 를 폴링하여 완료 시 출력 이미지를 다운로드합니다.

    Raises:
        TimeoutError: COMFYUI_TIMEOUT 초 초과
        RuntimeError: 워크플로우 완료됐으나 이미지 없음
    """
    deadline = time.time() + COMFYUI_TIMEOUT
    elapsed  = 0

    while time.time() < deadline:
        history = _http_get(f"/history/{prompt_id}")

        if prompt_id in history:
            entry   = history[prompt_id]
            outputs = entry.get("outputs", {})

            for node_output in outputs.values():
                if "images" not in node_output:
                    continue
                img_info = node_output["images"][0]
                params   = urllib.parse.urlencode({
                    "filename" : img_info["filename"],
                    "subfolder": img_info.get("subfolder", ""),
                    "type"     : img_info.get("type", "output"),
                })
                img_url = f"{COMFYUI_URL}/view?{params}"
                with urllib.request.urlopen(img_url, timeout=30) as r:
                    result_img = Image.open(io.BytesIO(r.read())).copy()
                logger.info(
                    f"[Stage 2] 결과 이미지 수신 완료 — "
                    f"size={result_img.size}, mode={result_img.mode}"
                )
                return result_img

            raise RuntimeError(
                "ComfyUI 워크플로우가 완료됐으나 출력 이미지가 없습니다. "
                "workflow_api.json의 SaveImage 노드를 확인하세요."
            )

        time.sleep(COMFYUI_POLL_INTERVAL)
        elapsed += COMFYUI_POLL_INTERVAL
        if elapsed % 30 == 0:
            logger.info(f"[Stage 2] 대기 중... ({elapsed}초 경과)")

    raise TimeoutError(
        f"ComfyUI가 {COMFYUI_TIMEOUT}초 내에 완료되지 않았습니다. "
        "ComfyUI 콘솔에서 워크플로우 실행 상태를 확인하세요."
    )


def generate_fitting_with_comfyui(
    person_img:  Image.Image,
    clothes_img: Image.Image,
    mask_img:    Image.Image,
) -> Image.Image:
    """
    ComfyUI API를 통해 SDXL + IPAdapter + ControlNet 가상 피팅 이미지를 생성합니다.

    Hardware note:
        RTX 3090 Ti (24GB VRAM) → workflow_api.json에서 해상도 1024px 이상 설정 권장

    Args:
        person_img:  사람 전신 PIL Image
        clothes_img: 의류 PIL Image
        mask_img:    Stage 1 흑백 마스크 PIL Image ("L" mode)

    Returns:
        피팅 완성 PIL Image

    Raises:
        FileNotFoundError: workflow_api.json 없음
        OSError:           ComfyUI 서버 연결 실패
        TimeoutError:      응답 타임아웃
        RuntimeError:      기타 워크플로우 오류
    """
    logger.info("[Stage 2] ComfyUI API 파이프라인 시작")

    if not WORKFLOW_PATH.exists():
        raise FileNotFoundError(
            f"workflow_api.json을 찾을 수 없습니다: {WORKFLOW_PATH}\n"
            "ComfyUI WebUI에서 워크플로우를 'Save (API Format)'으로 내보내 저장하세요."
        )

    with open(WORKFLOW_PATH, "r", encoding="utf-8") as f:
        workflow_template = json.load(f)

    run_id        = uuid.uuid4().hex[:8]
    person_name   = _upload_image(person_img,  f"person_{run_id}.png")
    clothes_name  = _upload_image(clothes_img, f"clothes_{run_id}.png")
    mask_name     = _upload_image(mask_img,    f"mask_{run_id}.png")

    workflow  = _inject_images(workflow_template, person_name, clothes_name, mask_name)
    prompt_id = _queue_prompt(workflow)
    result    = _poll_result(prompt_id)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 통합 API — Gradio 프론트엔드 진입점
# ─────────────────────────────────────────────────────────────────────────────

def process_virtual_fitting(
    person_img:  Image.Image,
    clothes_img: Image.Image,
) -> Image.Image:
    """
    가상 피팅 파이프라인 통합 진입점.

    Gradio에서 직접 호출됩니다.
    각 단계 실패 시 상세 에러를 로깅하고, 예외를 re-raise합니다.
    Gradio는 캐치되지 않은 예외를 UI 에러 토스트로 표시하므로 앱이 다운되지 않습니다.

    Args:
        person_img:  사람 전신 이미지 (PIL.Image)
        clothes_img: 피팅할 의류 이미지 (PIL.Image)

    Returns:
        완성된 가상 피팅 PIL Image
    """
    # ── 입력 검증 ───────────────────────────────
    if person_img is None or clothes_img is None:
        raise ValueError("사람 이미지와 옷 이미지를 모두 업로드해 주세요.")

    logger.info("=" * 60)
    logger.info("가상 피팅 파이프라인 시작")
    logger.info(f"  person_img  : size={person_img.size}, mode={person_img.mode}")
    logger.info(f"  clothes_img : size={clothes_img.size}, mode={clothes_img.mode}")

    # ── Stage 1 : SAM2 마스킹 ───────────────────
    try:
        mask_img = mask_clothes_with_sam2(clothes_img)
    except ImportError:
        logger.exception("[Stage 1] SAM2 패키지 오류")
        raise
    except RuntimeError:
        logger.exception("[Stage 1] SAM2 마스크 생성 실패")
        raise
    except Exception:
        logger.exception("[Stage 1] 예상치 못한 오류")
        raise

    # ── Stage 2 : ComfyUI 가상 피팅 ─────────────
    try:
        fitting_img = generate_fitting_with_comfyui(person_img, clothes_img, mask_img)
    except FileNotFoundError:
        logger.exception("[Stage 2] workflow_api.json 없음")
        raise
    except OSError:
        logger.exception(
            f"[Stage 2] ComfyUI 서버({COMFYUI_URL}) 연결 실패 — "
            "ComfyUI가 실행 중인지 확인하세요."
        )
        raise
    except TimeoutError:
        logger.exception("[Stage 2] ComfyUI 응답 타임아웃")
        raise
    except Exception:
        logger.exception("[Stage 2] 예상치 못한 오류")
        raise

    logger.info(f"파이프라인 완료 — 결과: size={fitting_img.size}, mode={fitting_img.mode}")
    logger.info("=" * 60)
    return fitting_img


# ─────────────────────────────────────────────────────────────────────────────
# 로컬 단독 실행 테스트
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    person_path  = sys.argv[1] if len(sys.argv) > 1 else "test_person.jpg"
    clothes_path = sys.argv[2] if len(sys.argv) > 2 else "test_clothes.jpg"

    try:
        person  = Image.open(person_path)
        clothes = Image.open(clothes_path)
    except FileNotFoundError as e:
        print(f"[오류] 테스트 이미지 없음: {e}")
        sys.exit(1)

    try:
        result = process_virtual_fitting(person, clothes)
        out_path = "output_fitting.png"
        result.save(out_path)
        print(f"[완료] 결과 저장: {out_path}  (size={result.size})")
    except Exception as e:
        print(f"[실패] {e}")
        sys.exit(1)
