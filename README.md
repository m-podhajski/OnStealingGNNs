# On Stealing Graph Neural Network Models

An official implementation of "[On Stealing Graph Neural Network Models](https://arxiv.org/abs/2511.07170)" (AAAI 2026).

## Installation

```bash
pip install -r requirements.txt
```

## Experiments
Inductive setting:
```
python main_inductive.py --dataset=CS --query_size=100
```

Transductive setting:
```
python main_transductive.py ---dataset=Cora --query_size=10
```
