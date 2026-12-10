# Final Project ME561: Teaching Unitree Go1 how to walk

Final Project presentation can be found here: https://canva.link/go1-ppo-presentation and the project report is [ME561-Final-Project-Report.pdf](ME561-Final-Project-Report.pdf).

## Set up environment
Create a virtual environment with Python 3.12 in Conda

```bash
conda create -n finalProjectGo1 python=3.12
conda activate finalProjectGo1
```

Install all the required libraries from the [requirements.txt](requirements.txt) files
```bash
pip install -r requirements.txt
```

## Training

Training the main run for seed 0.
```bash
python train.py  
```

Training all 4 experiments for seeds [0,1,2,3,4]
```bash
python train.py --all 
```

## Evaluation
Testing all the results. The code generates results.csv, plots in PPO_figs/, and videos in videos/
```bash
python evaluate.py  
```

One individual run can be tested as well
```bash
python evaluate.py  --run full --seed 0 
```
