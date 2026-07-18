.PHONY: install test run
install:
	pip install -r requirements.txt

test:
	python -m pytest -q

run:
	python -m monitor.cli all
