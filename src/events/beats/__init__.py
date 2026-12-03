"""BEATs fine-tuned on AudioSet strong labels: the sound-event model of the service.

``model.py``, ``backbone.py`` and ``modules.py`` are Microsoft's BEATs inference code
(https://github.com/microsoft/unilm/tree/master/beats, MIT, see ``LICENSE`` here) as
PretrainedSED (https://github.com/fschmid56/PretrainedSED, MIT, Copyright (c) 2024
Florian Schmid) ships it; only their import lines differ. ``network.py`` puts the
frame-wise strong-label head of PretrainedSED on top and loads its ``BEATs_strong_1``
checkpoint. ``classes.py`` names the 447 outputs.

Nothing here is imported until the model loads: the vendored modules need torch and
torchaudio, which the unit tests run without.
"""
