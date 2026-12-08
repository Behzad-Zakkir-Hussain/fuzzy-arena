
# Fuzzy Arena

A Python-based application for comparing strings using fuzzy matching and string distance algorithms. Built with Streamlit, it provides an interactive interface to explore and evaluate text similarity.

## 🚀 Live Demo

[Try Fuzzy Arena](https://fuzzy-arena.streamlit.app/)

## ✨ Features

- Compare strings using different string similarity and distance methods.
- Explore fuzzy matching results through an interactive Streamlit interface.
- Run benchmarks to evaluate algorithm performance.
- Use dictionary-based data for spelling and matching operations.
- Run automated tests using Pytest.

## 🛠️ Technologies Used

- Python
- Streamlit
- RapidFuzz
- Jellyfish
- Pytest

## 📁 Project Structure

```text
fuzzy-arena/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── results/
├── tests/
│   └── test_distances.py
│
├── app.py
├── benchmark.py
├── distances.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Behzad-Zakkir-Hussain/fuzzy-arena.git
```

### 2. Navigate to the project folder

```bash
cd fuzzy-arena
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🧪 Running Tests

Run the following command to execute the tests:

```bash
python -m pytest tests/
```

## 📊 Benchmark

To run the benchmark script:

```bash
python benchmark.py
```

## 📂 Dataset

The project includes datasets stored in:

- `data/raw/` – Original datasets.
- `data/processed/` – Processed datasets.

## 👨‍💻 Author

**Behzad Zakkir Hussain**

BCA Graduate | Data Science Intern

