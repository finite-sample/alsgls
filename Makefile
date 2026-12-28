.PHONY: ci-docker
ci-docker:
	docker run --rm -v "$(CURDIR):/work:ro" -w /work \
	  -e UV_NO_CACHE=1 -e UV_PROJECT_ENVIRONMENT=/tmp/env \
	  -e PYTHONDONTWRITEBYTECODE=1 -e COVERAGE_FILE=/tmp/.coverage \
	  -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
	  python:3.14-bookworm sh -ec '\
	    pip install --quiet --no-cache-dir uv; \
	    uv sync --frozen --no-install-project --extra pandas; \
	    export PATH=/tmp/env/bin:$$PATH PYTHONPATH=/work/src; \
	    ruff check --no-cache; ruff format --check --no-cache; \
	    pyright --pythonpath /tmp/env/bin/python; pydoclint src; \
	    python -m pytest -p no:cacheprovider -q --cov=alsgls --cov-fail-under=88'
