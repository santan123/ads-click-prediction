from ads_click_prediction.pipelines.training_pipeline import run_training_pipeline

if __name__ == "__main__":
    result,score_f1 = run_training_pipeline()
    print(f"F1 mean:{result["f1_mean"]}")
    print(f"F1 std:{result["f1_std"]}")
    print(f"Evaluation score:{score_f1}")
    
