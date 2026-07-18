.PHONY: install test run clean
install:
	pip install -r requirements.txt

test:
	python -m pytest -q

run:
	python -m monitor.cli all

clean:
	rm -rf data/raw/* data/processed/* cache/*
