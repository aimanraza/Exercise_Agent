# Exercise Agent 🏋️‍♂️

This repository provides a **skeleton-based exercise evaluation system** using a Graph Convolutional Network (GCN) model.  
The main script (`ExerciseAgent.py`) runs the application, with helper utilities and a pre-trained model included.  

---

## 📂 Repository Structure
```
.
├── ExerciseAgent.py      # Main entry point (run this file)
├── Evaluate_pose.py      # Helper functions for pose evaluation
├── train2.keras          # Pre-trained GCN model for evaluation
└── requirements.txt      # Python dependencies
```

---

## 🚀 Getting Started

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/your-username/your-repo.git
cd your-repo
```

### 2️⃣ Install Dependencies
It’s recommended to use a virtual environment:
```bash
python -m venv venv
source venv/bin/activate   # (Linux/Mac)
venv\Scriptsctivate      # (Windows)

pip install -r requirements.txt
```

### 3️⃣ Run the Application
```bash
python ExerciseAgent.py
```

---

## 🛠️ Components

- **ExerciseAgent.py**  
  The main script to run the exercise agent system.  

- **Evaluate_pose.py**  
  Contains pose estimation and evaluation logic, imported inside `ExerciseAgent.py`.  

- **train2.keras**  
  Pre-trained Graph Convolutional Network (GCN) model used for skeleton-based action recognition.  

- **requirements.txt**  
  List of required Python packages. Install using:  
  ```bash
  pip install -r requirements.txt
  ```

---

## 📌 Notes
- Ensure that `train2.keras` is present in the same directory; otherwise, model loading will fail.  
- Modify `requirements.txt` if additional dependencies are needed.  
- Tested with **Python 3.9+**.

---

## 📜 License
This project is for research and educational purposes.  
Please cite or credit if you use this code.
