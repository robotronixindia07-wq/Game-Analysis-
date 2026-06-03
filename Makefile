CLIP   ?= samples/clip1.mp4
COLORS ?=

infer:
	python src/infer.py --clips $(CLIP) $(if $(COLORS),--colors "$(COLORS)",)

track:
	python src/track.py --clip $(CLIP)

install:
	pip install -r requirements.txt

.PHONY: infer track install