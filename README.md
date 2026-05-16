# Deep Learning Assignment 1 — Solution
**Course:** AI2100 / AI5100 / CS5480 — IIT Hyderabad, Spring 2026

## Prerequisites
```bash
pip install numpy matplotlib scikit-learn scipy reportlab
```

## Folder Structure
```
DL_A1/
├── README.md
├── Q1_NeuralNet/
│   └── neural_network.py        # ANN + Backprop (XOR & Cosine)
├── Q3_BackpropCalc/
│   └── backprop_calculation.py  # Exact one-step GD (CE + Hinge)
├── Q4_CampusData/
│   ├── data_generation.py       # Dataset generator
│   └── campus_life_dataset.csv  # 5000-sample dataset
├── Q5_Adaline/
│   └── adaline.py               # ADALINE + experiments
├── Q6_DeepNet/
│   ├── activations.py           # All activation functions
│   ├── optimizers.py            # 7 optimizers incl. Muon
│   ├── mlp.py                   # Flexible MLP class
│   └── experiments.py           # All ablation experiments
├── Q7_KernelNN/
│   └── kernel_neural.py         # Neural kernel SVR
└── Assignment1_Solution_Report.pdf
```

## Running Order (IMPORTANT — run Q4 first)
```bash
python Q4_CampusData/data_generation.py   # generates CSV
python Q1_NeuralNet/neural_network.py
python Q3_BackpropCalc/backprop_calculation.py
python Q5_Adaline/adaline.py
python Q6_DeepNet/experiments.py
python Q7_KernelNN/kernel_neural.py
```
