"""
Model evaluation utilities
"""
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd
import numpy as np

class ModelEvaluator:
    def __init__(self):
        self.results = {}
    
    def plot_confusion_matrix(self, y_true, y_pred, model_name, save_path=None):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Real', 'Fake'], 
                   yticklabels=['Real', 'Fake'])
        plt.title(f'{model_name} Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        if save_path:
            plt.savefig(save_path)
        plt.show()
    
    def plot_training_history(self, history, model_name, save_path=None):
        """Plot training history for deep learning models"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Plot accuracy
        ax1.plot(history.history['accuracy'], label='Training Accuracy')
        ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title(f'{model_name} Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        
        # Plot loss
        ax2.plot(history.history['loss'], label='Training Loss')
        ax2.plot(history.history['val_loss'], label='Validation Loss')
        ax2.set_title(f'{model_name} Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
        plt.show()
    
    def compare_models(self, results_dict, save_path=None):
        """Compare multiple models"""
        model_names = list(results_dict.keys())
        accuracies = []
        
        for model_name in model_names:
            if 'accuracy' in results_dict[model_name]:
                accuracies.append(results_dict[model_name]['accuracy'])
            elif 'test_accuracy' in results_dict[model_name]:
                accuracies.append(results_dict[model_name]['test_accuracy'])
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(model_names, accuracies, color=['skyblue', 'lightcoral', 'lightgreen', 'gold'])
        plt.title('Model Accuracy Comparison')
        plt.xlabel('Models')
        plt.ylabel('Accuracy')
        plt.ylim(0, 1)
        
        # Add value labels on bars
        for bar, acc in zip(bars, accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{acc:.3f}', ha='center', va='bottom')
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
        plt.show()
    
    def generate_report(self, results_dict, save_path=None):
        """Generate comprehensive evaluation report"""
        report_data = []
        
        for model_name, results in results_dict.items():
            if 'accuracy' in results:
                accuracy = results['accuracy']
            elif 'test_accuracy' in results:
                accuracy = results['test_accuracy']
            else:
                accuracy = 'N/A'
            
            report_data.append({
                'Model': model_name,
                'Accuracy': accuracy,
                'Type': 'ML' if model_name in ['logistic_regression', 'svm', 'random_forest', 'naive_bayes'] else 'DL'
            })
        
        df_report = pd.DataFrame(report_data)
        
        if save_path:
            df_report.to_csv(save_path, index=False)
        
        return df_report

def evaluate_all_models(ml_results, dl_results, save_plots=True):
    """Evaluate all trained models"""
    evaluator = ModelEvaluator()
    
    # Combine results
    all_results = {**ml_results, **dl_results}
    
    # Compare models
    evaluator.compare_models(all_results, 
                           save_path='docs/model_comparison.png' if save_plots else None)
    
    # Generate report
    report = evaluator.generate_report(all_results, 
                                     save_path='docs/evaluation_report.csv' if save_plots else None)
    
    print("Model Evaluation Report:")
    print(report.to_string(index=False))
    
    return evaluator, report