# Fish Species Classifier – local web app

## Folder layout
```
fish-app/
├── app.py
├── requirements.txt
├── fish_model.keras      <- created from your notebook (step 1)
├── class_names.json      <- created from your notebook (step 1)
└── templates/
    └── index.html
```

## Steps
1. Open your notebook, train the model, then add and run the code from
   `save_model_snippet.py` as a new last cell. Copy the two files it creates
   (`fish_model.keras`, `class_names.json`) into this folder.
2. Install packages (a virtual environment is recommended):
   ```
   pip install -r requirements.txt
   ```
3. Start the server:
   ```
   python app.py
   ```
4. Open http://localhost:5000 in your browser.
