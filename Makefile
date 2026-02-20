.PHONY: preprocess train evaluate all

preprocess:
	pip install -r requirements.txt
	python src/preprocess.py