.PHONY: install train evaluate app tensorboard clean

install:
	python -m pip install -e .

train:
	python train.py

evaluate:
	python evaluate.py

app:
	streamlit run app/streamlit_app.py

tensorboard:
	tensorboard --logdir reports/tensorboard

clean:
	python -c "from pathlib import Path; import shutil; [shutil.rmtree(p) for p in (Path('reports/evaluation'), Path('reports/tensorboard')) if p.exists()]"
