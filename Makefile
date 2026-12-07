ODM_REPO := https://github.com/apirrone/Open_Duck_Mini.git
ODM_SHA := b23317a485b3cec7d8417f352478778b3475173c
ODM_DIR := third_party/open_duck_mini_v2

.PHONY: assets doctor sweep stand test

assets:
	@if [ ! -f "$(ODM_DIR)/scene.xml" ]; then \
		tmp=$$(mktemp -d); \
		trap 'rm -rf "$$tmp"' EXIT; \
		git -C "$$tmp" init -q; \
		git -C "$$tmp" fetch -q --depth 1 "$(ODM_REPO)" "$(ODM_SHA)"; \
		git -C "$$tmp" sparse-checkout set LICENSE mini_bdx/robots/open_duck_mini_v2; \
		git -C "$$tmp" checkout -q FETCH_HEAD; \
		mkdir -p "$(ODM_DIR)"; \
		cp "$$tmp/LICENSE" "$(ODM_DIR)/LICENSE"; \
		cp "$$tmp/mini_bdx/robots/open_duck_mini_v2/"*.xml "$$tmp/mini_bdx/robots/open_duck_mini_v2/"*.stl "$(ODM_DIR)/"; \
	fi

doctor:
	uv run python scripts/test.py

sweep:
	PYTHONPATH=. uv run python scripts/torque_sweep.py

stand:
	PYTHONPATH=. uv run mjpython scripts/torque_sweep.py --view

test:
	PYTHONPATH=. uv run python -m unittest discover -s tests -v
