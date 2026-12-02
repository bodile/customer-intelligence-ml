UV ?= uv
export UV_CACHE_DIR ?= .uv-cache

.PHONY: demo check dashboard

demo:
	$(UV) run --offline --no-sync customer-ml demo

check:
	$(UV) run --offline --no-sync ruff check .
	$(UV) run --offline --no-sync ruff format --check .
	$(UV) run --offline --no-sync pytest -q
	$(UV) run --offline --no-sync customer-ml demo --profile ci --output artifacts/ci

dashboard:
	$(UV) run --offline --no-sync streamlit run app/streamlit_app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
