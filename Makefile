PYTHON ?= python3
STANDARD_DIR := artifacts/resnet18_standard
GLOBAL_DIR := artifacts/resnet18_globalnorm
REPORT_DIR := artifacts/report

.PHONY: setup train-standard train-globalnorm report package local docs clean-lite

setup:
	$(PYTHON) -m pip install -r requirements.txt

train-standard:
	mkdir -p $(STANDARD_DIR)
	$(PYTHON) resnet18_standard.py \
		--epochs 10 \
		--batch-size 256 \
		--learning-rate 0.001 \
		--optimizer adamw \
		--workers 12 \
		--experiment-name resnet18_standard \
		--output-root artifacts \
		> $(STANDARD_DIR)/train.out \
		2> $(STANDARD_DIR)/train.err

train-globalnorm:
	mkdir -p $(GLOBAL_DIR)
	$(PYTHON) resnet18_globalnorm.py \
		--epochs 10 \
		--batch-size 256 \
		--learning-rate 0.001 \
		--optimizer adamw \
		--workers 12 \
		--experiment-name resnet18_globalnorm \
		--output-root artifacts \
		> $(GLOBAL_DIR)/train.out \
		2> $(GLOBAL_DIR)/train.err

report:
	$(PYTHON) generate_report.py \
		--standard-dir $(STANDARD_DIR) \
		--globalnorm-dir $(GLOBAL_DIR) \
		--report-dir $(REPORT_DIR)
	cd $(REPORT_DIR) && pdflatex -interaction=nonstopmode assignment2_report.tex >/dev/null
	cd $(REPORT_DIR) && pdflatex -interaction=nonstopmode assignment2_report.tex >/dev/null

package:
	$(PYTHON) assemble_submission.py

local:
	./run_local_experiments.sh

docs:
	mkdir -p docs/figures
	cp $(REPORT_DIR)/assignment2_report.pdf docs/assignment2_report.pdf
	cp $(REPORT_DIR)/loss_curves.png docs/figures/loss_curves.png
	cp $(REPORT_DIR)/accuracy_curves.png docs/figures/accuracy_curves.png

clean-lite:
	rm -rf __pycache__ .ipynb_checkpoints
