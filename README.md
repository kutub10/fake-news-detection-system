# Fake News Detection System

## Overview

This project detects fake news using a stacking ensemble model.

### Base Models

- Logistic Regression
- Naive Bayes
- Support Vector Machine
- Random Forest

### Meta Model

- Logistic Regression

The meta model combines predictions from all base models to make the final decision.

---

## Project Structure

```text
backend/
frontend/
models/
data/
analysis/
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Run API

```bash
python backend/api.py
```

Open:

http://127.0.0.1:5000/app
