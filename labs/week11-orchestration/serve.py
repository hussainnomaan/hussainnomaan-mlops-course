from pipeline import delivery_pipeline

if __name__ == "__main__":
    delivery_pipeline.serve(name="nightly-retrain", cron="* * * * *")
