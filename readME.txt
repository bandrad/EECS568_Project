# Task 1: Mortality
python baseline_synthetic_mimic3_rnn.py --task mortality --model retain --seed 42
python baseline_synthetic_mimic3_rnn.py --task mortality --model retain --seed 43
python baseline_synthetic_mimic3_rnn.py --task mortality --model retain --seed 44

# Task 2: Prolonged Stay 
python baseline_synthetic_mimic3_rnn.py --task los --model retain --seed 42
python baseline_synthetic_mimic3_rnn.py --task los --model retain --seed 43
python baseline_synthetic_mimic3_rnn.py --task los --model retain --seed 44

# Ablation 1: Remove Ontology Hierarchy
python baseline_synthetic_mimic3_rnn.py --task mortality --model retain --ablate_ontology --seed 42
python baseline_synthetic_mimic3_rnn.py --task mortality --model retain --ablate_ontology --seed 43
python baseline_synthetic_mimic3_rnn.py --task mortality --model retain --ablate_ontology --seed 44

# Ablation 2: Remove Code Dropout
python baseline_synthetic_mimic3_rnn.py --task mortality --model retain --ablate_code_dropout --seed 42
python baseline_synthetic_mimic3_rnn.py --task mortality --model retain --ablate_code_dropout --seed 43
python baseline_synthetic_mimic3_rnn.py --task mortality --model retain --ablate_code_dropout --seed 44