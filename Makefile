.PHONY: install dev test lint train eval serve docker samples

install:
	pip install -e .

dev:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check src tests

train:
	docuscan train

eval:
	docuscan eval --n 200 --mode text
	docuscan eval --n 50 --mode photo

serve:
	docuscan serve --reload

samples:
	docuscan synth --out samples --n 12 --format photo

docker:
	docker compose up -d --build
