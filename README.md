mitigation_reconstruction_attack/
│
├── CheXpert-v1.0-small/
│   ├── CheXpert-v1.0-small/
│   │   ├── valid/                              # Validation images directory
│   │   └── train/                              # Training images directory
│   ├── valid.csv                               # Validation metadata
│   └── train.csv                               # Training metadata
│
├── models/
│   ├── resnet.py              # Standard ResNet model
│   ├── resnet_dp.py           # ResNet model with Differential Privacy integration
│
├── results/
│   ├── models/                # Saved federated models
│   ├── client_gradients/      # Gradients saved for analysis
│   ├── attacks/               # Results from reconstruction attacks
│   ├── plots/                 # Visualizations (PSNR, AUC-ROC, etc.)
│   └── logs/                  # Logs for debugging and tracking
│
├── notebooks/
│   ├── 01_data_exploration.ipynb         # Data exploration and preprocessing
│   ├── 02_data_pre_FL_train.ipynb        # Federated Learning training
│   ├── 03_dp_privacy.ipynb               # Differential privacy experiments
│   └── 04_reconstruction_attack.ipynb    # Reconstruction attack analysis
│
├── README.md                              # Project overview and instructions
├──data│ 
│   ├── valid/                              # Validation images directory  after 01_data_exploration.ipynb runs
│   ├── train/                              # Training images directory after 01_data_exploration.ipynb runs
│   ├── valid_processed.csv                  # Validation metadata  after 01_data_exploration.ipynb  runs
│   └── train_processed.csv   


this is the structure of the project.Since dataset is two large .download from the kaggle website and assign each file in the data set as per the structure of the project above.


### Downloading the Dataset

The dataset is not included in the zip file due to its large size. Please follow these steps to download and set up the CheXpert dataset correctly:

1. Create a Kaggle account if you do not have one.
2. Navigate to the [CheXpert dataset page on Kaggle](https://www.kaggle.com/datasets/ashery/chexpert).
3. Download the dataset.
4. Extract the dataset and ensure the directory structure matches the `CheXpert-v1.0-small/` paths specified above in the project structure.

### Installation

Ensure you have Python 3.12.6 installed, then run the following commands to install necessary packages:

```bash
pip install -r requirements.txt

```

Place the Model Scripts and the jupyter notebook files as per the project structure above: Ensure that resnet.py and resnet_dp.py are placed within the models/ directory.And the notebooks in the folder notebooks/dirctory.

Run the Notebooks Sequentially: Open and run the Jupyter notebooks located in the notebooks/ directory in the following order:

01_data_exploration.ipynb for initial data setup and preprocessing.
02_data_pre_FL_train.ipynb for federated learning training.
03_dp_privacy.ipynb for differential privacy experiments.
04_reconstruction_attack.ipynb for analyzing reconstruction attacks.
This order is essential to ensure that each step logically follows from the last, as each notebook prepares data and models for the subsequent steps.

