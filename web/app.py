import sys
from pathlib import Path

from fastapi import FastAPI, File, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from web import config
from web.schemas import PairPredictRequest
from web.services.custom_graph_service import CustomGraphService
from web.services.inference_service import InferenceService
from web.services.model_manager import ModelManager
from web.services.report_service import ReportService
from web.services.storage_service import StorageService

WEB_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEB_DIR / "static"
TEMPLATES_DIR = WEB_DIR / "templates"
FIGURES_DIR = config.FIGURES_DIR

app = FastAPI(
    title="GCN Social Link Prediction — Demo & Research Studio",
    description="Ứng dụng trình diễn mô hình GCN cải tiến trong dự đoán liên kết mạng xã hội.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if FIGURES_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

model_manager = ModelManager()
inference_service = InferenceService(model_manager)
report_service = ReportService()
custom_graph_service = CustomGraphService(model_manager.device)
storage_service = StorageService()


@app.exception_handler(ValueError)
async def value_error_handler(_request: Request, exc: ValueError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(FileNotFoundError)
async def file_not_found_handler(_request: Request, exc: FileNotFoundError):
    return JSONResponse(status_code=404, content={"detail": str(exc)})


@app.exception_handler(Exception)
async def generic_exception_handler(_request: Request, _exc: Exception):
    # Không hiển thị traceback kỹ thuật ra ngoài cho người dùng
    return JSONResponse(
        status_code=500,
        content={"detail": "Đã xảy ra lỗi xử lý phía máy chủ. Vui lòng kiểm tra lại dữ liệu đầu vào."},
    )


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    index_file = TEMPLATES_DIR / "index.html"
    if index_file.exists():
        return templates.TemplateResponse(request=request, name="index.html", context={})
    return HTMLResponse(
        "<h2>Backend FastAPI đã sẵn sàng (Giai đoạn 1). Giao diện sẽ được tích hợp ở Giai đoạn 2.</h2>"
    )


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "app_env": config.APP_ENV,
        "device": str(model_manager.device),
        "low_memory_mode": model_manager.low_memory_mode,
        "max_cached_datasets": model_manager.max_cached_datasets,
        "enable_mode2_training": config.ENABLE_MODE2_TRAINING,
        "storage_backend": storage_service.backend_name,
        "datasets": model_manager.list_datasets(),
    }


@app.get("/api/history")
async def get_recent_history(limit: int = Query(default=15, ge=1, le=50)):
    return {
        "storage_backend": storage_service.backend_name,
        "items": storage_service.list_recent(limit=limit),
    }


@app.get("/api/datasets")
async def get_datasets(preload: str | None = Query(default=None)):
    if preload:
        model_manager.get_bundle(preload)
    return {"datasets": model_manager.list_datasets()}


@app.get("/api/predict/random")
async def get_random_node(dataset: str = Query(default="cora")):
    return inference_service.get_random_node(dataset)


@app.get("/api/predict/node")
async def predict_node(
    dataset: str = Query(default="cora"),
    node_id: int = Query(..., ge=0),
    top_k: int = Query(default=10, ge=1, le=30),
):
    result = inference_service.predict_for_node(dataset_key=dataset, node_id=node_id, top_k=top_k)
    top1 = result["recommendations_improved"][0] if result["recommendations_improved"] else None
    top_str = f"#{top1['node_id']} ({top1['improved_prob']*100:.1f}%)" if top1 else "—"
    storage_service.log_event(
        action_type="predict_node",
        dataset=result["dataset"],
        query_summary=f"Node #{node_id} (Top-{top_k})",
        top_result=top_str,
        inference_ms=result["inference_ms"],
    )
    return result


@app.post("/api/predict/pair")
async def predict_pair(payload: PairPredictRequest):
    result = inference_service.predict_pair(dataset_key=payload.dataset, u=payload.u, v=payload.v)
    storage_service.log_event(
        action_type="predict_pair",
        dataset=result["dataset"],
        query_summary=f"Pair (#{payload.u}, #{payload.v})",
        top_result=f"Imp={result['improved_prob']*100:.1f}% vs Base={result['baseline_prob']*100:.1f}%",
        inference_ms=result["inference_ms"],
    )
    return result


@app.get("/api/reports")
async def get_reports():
    return report_service.get_full_report()


@app.post("/api/custom/upload")
async def upload_custom_graph(file: UploadFile = File(...)):
    raw_bytes = await file.read()
    return custom_graph_service.parse_and_register(file.filename or "", raw_bytes)


@app.post("/api/custom/sample")
async def load_sample_custom_graph():
    sample_file = STATIC_DIR / "karate_club_1977.csv"
    if not sample_file.exists():
        raise FileNotFoundError("Không tìm thấy file dữ liệu thật karate_club_1977.csv.")
    return custom_graph_service.parse_and_register(sample_file.name, sample_file.read_bytes())


@app.get("/api/custom/predict")
async def predict_custom_node(
    graph_id: str = Query(..., min_length=4),
    node_name: str = Query(..., min_length=1),
    top_k: int = Query(default=10, ge=1, le=30),
):
    return custom_graph_service.predict_for_node(graph_id=graph_id, node_name=node_name, top_k=top_k)


@app.post("/api/custom/train")
async def train_custom_graph(graph_id: str = Query(..., min_length=4)):
    result = custom_graph_service.train_improved_gcn_mode2(graph_id=graph_id)
    m = result["metrics"]
    storage_service.log_event(
        action_type="custom_train",
        dataset="custom_csv",
        query_summary=f"Mode 2 Improved GCN ({graph_id[:8]})",
        top_result=f"AUC={m['test_auc']:.4f} | AP={m['test_ap']:.4f} | F1={m['test_f1']:.4f}",
        inference_ms=round(float(m["train_seconds"]) * 1000.0, 2),
    )
    return result

