FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180 HF_HUB_ETAG_TIMEOUT=40 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 YOLO_AUTOINSTALL=False HOME=/home/app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/* && useradd -m -u 1000 app
WORKDIR /home/app/service
COPY App/Requirements.txt App/Requirements.txt
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu torchvision==0.23.0+cpu && pip install -r App/Requirements.txt
COPY App/app.py App/forensic_models.py App/
COPY App/model/trained_models_and_results/ App/model/trained_models_and_results/
RUN python -c "from pathlib import Path; p=list(Path('App').rglob('*.pt')); assert len(p)==3 and all(x.stat().st_size>1024 for x in p), 'Git LFS checkout required'"
USER app
EXPOSE 7860
CMD ["python","-m","streamlit","run","App/app.py","--server.address=0.0.0.0","--server.port=7860","--server.headless=true","--server.fileWatcherType=none","--server.maxMessageSize=300","--browser.gatherUsageStats=false","--client.showErrorDetails=none"]
