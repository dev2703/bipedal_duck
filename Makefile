ODM_REPO := https://github.com/apirrone/Open_Duck_Mini.git
ODM_SHA := b23317a485b3cec7d8417f352478778b3475173c
ODM_DIR := third_party/open_duck_mini_v2
ODM_STAMP := $(ODM_DIR)/.sha-$(ODM_SHA)
VIEWER_PY := $(if $(filter Darwin,$(shell uname -s)),mjpython,python)

.PHONY: assets sync lint doctor sweep pid lqr compliance gait rl_train rl_eval rl_stress rl_publish cad render electronics pcba head-act studio stand run-sim commission test

assets: $(ODM_STAMP)

$(ODM_STAMP):
	@set -eu; \
	tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	git -C "$$tmp" init -q; \
	git -C "$$tmp" remote add origin "$(ODM_REPO)"; \
	git -C "$$tmp" fetch -q --depth 1 --filter=blob:none origin "$(ODM_SHA)"; \
	git -C "$$tmp" sparse-checkout set --no-cone /LICENSE '/mini_bdx/robots/open_duck_mini_v2/*.xml' '/mini_bdx/robots/open_duck_mini_v2/*.stl'; \
	git -C "$$tmp" checkout -q FETCH_HEAD; \
	rm -rf "$(ODM_DIR)"; \
	mkdir -p "$(ODM_DIR)"; \
	cp "$$tmp/LICENSE" "$(ODM_DIR)/LICENSE"; \
	cp "$$tmp/mini_bdx/robots/open_duck_mini_v2/"*.xml "$$tmp/mini_bdx/robots/open_duck_mini_v2/"*.stl "$(ODM_DIR)/"; \
	touch "$@"

sync:
	uv sync --locked

lint:
	uv run --locked ruff check .

doctor: assets
	uv run --locked python -m scripts.doctor

sweep: assets
	uv run --locked python -m scripts.torque_sweep

pid: assets
	uv run --locked python -m scripts.pid_lab

lqr: assets
	uv run --locked python -m scripts.lqr_lab

compliance: assets
	uv run --locked python -m scripts.compliance_lab

gait: assets
	uv run --locked python -m scripts.gait_lab

rl_train: assets
	modal run rl/train_modal.py --profile stress --resume --deadline-s 780

rl_eval: assets
	uv run --locked --group rl python -m scripts.rl_lab

rl_stress: assets
	uv run --locked --group rl python -m scripts.rl_lab --stress

rl_publish: assets
	uv run --locked --group rl --with 'huggingface_hub>=0.30,<2' python -m rl.publish_hf

cad: assets
	uv run --locked --group cad python -m cad.export
	uv run --locked --group cad python -m scripts.cad_check
	uv run --locked --group cad python -m scripts.render_cad

render: assets
	uv run --locked python -m scripts.render_scene

electronics:
	uv run --locked python -m scripts.electronics_check

pcba: electronics

head-act: assets
	uv run --locked python -m scripts.head_act_lab

studio: assets
	uv run --locked python -m scripts.studio

stand: assets
	uv run --locked $(VIEWER_PY) -m scripts.stand

run-sim: assets
	uv run --locked python -m runtime.loop --sim --policy head_wave --cmd stand --seconds 4

commission:
	uv run --locked python -m runtime.commission --help

test: assets
	uv run --locked pytest
