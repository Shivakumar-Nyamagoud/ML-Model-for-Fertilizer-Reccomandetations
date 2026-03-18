** Step 1 : install dependensis **

- Run pip install CORSMiddleware

** Step 2 : Train model **

- Run py train_fertilizer.py

** Step 3 : use in treminal to run model **

- Run python -m uvicorn fertilizer_api:app --host 0.0.0.0 --port 8001 --reload
