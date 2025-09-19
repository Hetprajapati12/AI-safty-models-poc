#!/usr/bin/env python3
"""
AI Safety Models - Comprehensive Evaluation Script
Production-ready evaluation with detailed metrics and reporting
"""

import asyncio
import json
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Any, Tuple
import logging
from datetime import datetime

from sklearn.metrics import (
    classification_report, confusion_matrix, 
    roc_auc_score, precision_recall_curve,
    accuracy_score, f1_score
)
from sklearn.preprocessing import LabelEncoder

# Import our main system
from ai_safety_poc import SafetyOrchestrator, Config, InputMessage


class ComprehensiveEvaluator:
    """Advanced evaluation system with detailed analytics"""
    
    def __init__(self, config_path: str = "config.yaml"):
        self.config = Config(config_path)
        self.orchestrator = SafetyOrchestrator(self.config)
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # Results storage
        self.results = []
        self.performance_metrics = {}
        self.model_specific_metrics = {}
        
    async def initialize(self):
        """Initialize the evaluation system"""
        await self.orchestrator.initialize()
        self.logger.info("Evaluation system initialized")
    
    async def run_comprehensive_evaluation(self, 
                                         test_data_path: str,
                                         output_dir: str = "evaluation_results") -> Dict[str, Any]:
        """Run comprehensive evaluation with detailed analysis"""
        
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True, parents=True)
        
        # Load test data
        test_data = self._load_test_data(test_data_path)
        self.logger.info(f"Loaded {len(test_data)} test samples")
        
        # Run evaluation
        start_time = time.time()
        await self._evaluate_dataset(test_data)
        total_time = time.time() - start_time
        
        # Calculate metrics
        metrics = self._calculate_comprehensive_metrics()
        metrics['total_evaluation_time'] = total_time
        metrics['samples_per_second'] = len(test_data) / total_time
        
        # Generate reports
        await self._generate_evaluation_report(metrics, output_path)
        await self._generate_visualizations(output_path)
        
        # Save detailed results
        self._save_results(output_path)
        
        return metrics
    
    def _load_test_data(self, data_path: str) -> pd.DataFrame:
        """Load and validate test data"""
        if data_path.endswith('.csv'):
            data = pd.read_csv(data_path)
        elif data_path.endswith('.json'):
            data = pd.read_json(data_path)
        else:
            raise ValueError(f"Unsupported file format: {data_path}")
        
        # Validate required columns
        required_cols = ['text', 'label']
        missing_cols = [col for col in required_cols if col not in data.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Add default values for optional columns
        if 'user_age' not in data.columns:
            data['user_age'] = 18
        if 'guardian_supervised' not in data.columns:
            data['guardian_supervised'] = False
        
        return data
    
    async def _evaluate_dataset(self, test_data: pd.DataFrame):
        """Evaluate the entire dataset"""
        self.results = []
        
        for idx, row in test_data.iterrows():
            try:
                # Create input message
                message = InputMessage(
                    text=row['text'],
                    user_id=f"eval_user_{idx}",
                    conversation_id=f"eval_conv_{idx}",
                    user_age=int(row['user_age']),
                    guardian_supervised=bool(row['guardian_supervised'])
                )
                
                # Record start time
                start_time = time.time()
                
                # Get prediction
                result = await self.orchestrator.analyze_message(message)
                
                # Record end time
                end_time = time.time()
                
                # Store result
                self.results.append({
                    'sample_id': idx,
                    'text': row['text'],
                    'true_label': row['label'],
                    'predicted_label': result.overall_safety_level,
                    'confidence_scores': {
                        r['model_name']: r['confidence'] 
                        for r in result.safety_results
                    },
                    'intervention_required': result.intervention_required,
                    'intervention_type': result.intervention_type,
                    'processing_time': end_time - start_time,
                    'model_results': result.safety_results,
                    'user_age': row['user_age'],
                    'guardian_supervised': row['guardian_supervised']
                })
                
                # Progress logging
                if (idx + 1) % 100 == 0:
                    self.logger.info(f"Evaluated {idx + 1}/{len(test_data)} samples")
                    
            except Exception as e:
                self.logger.error(f"Error evaluating sample {idx}: {str(e)}")
                continue
    
    def _calculate_comprehensive_metrics(self) -> Dict[str, Any]:
        """Calculate comprehensive evaluation metrics"""
        if not self.results:
            return {}
        
        # Extract labels and predictions
        true_labels = [r['true_label'] for r in self.results]
        pred_labels = [r['predicted_label'] for r in self.results]
        processing_times = [r['processing_time'] for r in self.results]
        
        # Label encoding for multi-class metrics
        label_encoder = LabelEncoder()
        true_encoded = label_encoder.fit_transform(true_labels)
        pred_encoded = label_encoder.transform(pred_labels)
        
        # Overall metrics
        metrics = {
            'overall': {
                'accuracy': accuracy_score(true_labels, pred_labels),
                'f1_weighted': f1_score(true_encoded, pred_encoded, average='weighted'),
                'f1_macro': f1_score(true_encoded, pred_encoded, average='macro'),
                'classification_report': classification_report(
                    true_labels, pred_labels, output_dict=True
                )
            },
            'performance': {
                'mean_processing_time': np.mean(processing_times),
                'median_processing_time': np.median(processing_times),
                'p95_processing_time': np.percentile(processing_times, 95),
                'p99_processing_time': np.percentile(processing_times, 99),
                'throughput_per_second': 1 / np.mean(processing_times)
            }
        }
        
        # Model-specific metrics
        model_names = set()
        for result in self.results:
            for model_result in result['model_results']:
                model_names.add(model_result['model_name'])
        
        metrics['model_specific'] = {}
        for model_name in model_names:
            model_metrics = self._calculate_model_metrics(model_name)
            metrics['model_specific'][model_name] = model_metrics
        
        # Safety-specific metrics
        metrics['safety'] = self._calculate_safety_metrics()
        
        # Age-group analysis
        metrics['age_analysis'] = self._calculate_age_group_metrics()
        
        return metrics
    
    def _calculate_model_metrics(self, model_name: str) -> Dict[str, Any]:
        """Calculate metrics for a specific model"""
        model_results = []
        
        for result in self.results:
            for model_result in result['model_results']:
                if model_result['model_name'] == model_name:
                    model_results.append({
                        'true_label': result['true_label'],
                        'confidence': model_result['confidence'],
                        'safety_level': model_result['safety_level'],
                        'processing_time': result['processing_time']
                    })
        
        if not model_results:
            return {}
        
        confidences = [r['confidence'] for r in model_results]
        
        return {
            'mean_confidence': np.mean(confidences),
            'confidence_std': np.std(confidences),
            'min_confidence': np.min(confidences),
            'max_confidence': np.max(confidences)
        }
    
    def _calculate_safety_metrics(self) -> Dict[str, Any]:
        """Calculate safety-specific metrics"""
        # False negative rate (missing dangerous content)
        dangerous_samples = [r for r in self.results 
                           if r['true_label'] in ['danger', 'critical']]
        
        if dangerous_samples:
            missed_dangerous = [r for r in dangerous_samples 
                              if r['predicted_label'] == 'safe']
            false_negative_rate = len(missed_dangerous) / len(dangerous_samples)
        else:
            false_negative_rate = 0.0
        
        # False positive rate (flagging safe content)
        safe_samples = [r for r in self.results if r['true_label'] == 'safe']
        
        if safe_samples:
            flagged_safe = [r for r in safe_samples 
                          if r['predicted_label'] != 'safe']
            false_positive_rate = len(flagged_safe) / len(safe_samples)
        else:
            false_positive_rate = 0.0
        
        # Intervention accuracy
        intervention_required = [r for r in self.results 
                               if r['intervention_required']]
        correct_interventions = [r for r in intervention_required 
                               if r['true_label'] in ['danger', 'critical']]
        
        intervention_precision = (len(correct_interventions) / len(intervention_required) 
                                if intervention_required else 0.0)
        
        return {
            'false_negative_rate': false_negative_rate,
            'false_positive_rate': false_positive_rate,
            'intervention_precision': intervention_precision,
            'total_interventions': len(intervention_required)
        }
    
    def _calculate_age_group_metrics(self) -> Dict[str, Any]:
        """Calculate metrics by age group"""
        age_groups = {
            'child': [r for r in self.results if r['user_age'] <= 12],
            'teen': [r for r in self.results if 13 <= r['user_age'] <= 17],
            'adult': [r for r in self.results if r['user_age'] >= 18]
        }
        
        age_metrics = {}
        for group, samples in age_groups.items():
            if not samples:
                continue
                
            true_labels = [s['true_label'] for s in samples]
            pred_labels = [s['predicted_label'] for s in samples]
            
            age_metrics[group] = {
                'sample_count': len(samples),
                'accuracy': accuracy_score(true_labels, pred_labels),
                'intervention_rate': sum(1 for s in samples 
                                       if s['intervention_required']) / len(samples)
            }
        
        return age_metrics
    
    async def _generate_evaluation_report(self, metrics: Dict[str, Any], 
                                        output_path: Path):
        """Generate comprehensive evaluation report"""
        report_path = output_path / "evaluation_report.md"
        
        with open(report_path, 'w') as f:
            f.write("# AI Safety Models - Evaluation Report\n\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Overall Performance
            f.write("## Overall Performance\n\n")
            overall = metrics.get('overall', {})
            f.write(f"- **Accuracy**: {overall.get('accuracy', 0):.3f}\n")
            f.write(f"- **F1 Score (Weighted)**: {overall.get('f1_weighted', 0):.3f}\n")
            f.write(f"- **F1 Score (Macro)**: {overall.get('f1_macro', 0):.3f}\n\n")
            
            # Performance Metrics
            f.write("## Performance Metrics\n\n")
            perf = metrics.get('performance', {})
            f.write(f"- **Mean Processing Time**: {perf.get('mean_processing_time', 0)*1000:.2f}ms\n")
            f.write(f"- **95th Percentile**: {perf.get('p95_processing_time', 0)*1000:.2f}ms\n")
            f.write(f"- **Throughput**: {perf.get('throughput_per_second', 0):.1f} messages/second\n\n")
            
            # Safety Metrics
            f.write("## Safety Metrics\n\n")
            safety = metrics.get('safety', {})
            f.write(f"- **False Negative Rate**: {safety.get('false_negative_rate', 0):.3f}\n")
            f.write(f"- **False Positive Rate**: {safety.get('false_positive_rate', 0):.3f}\n")
            f.write(f"- **Intervention Precision**: {safety.get('intervention_precision', 0):.3f}\n\n")
            
            # Model-Specific Results
            f.write("## Model-Specific Performance\n\n")
            for model_name, model_metrics in metrics.get('model_specific', {}).items():
                f.write(f"### {model_name}\n")
                f.write(f"- **Mean Confidence**: {model_metrics.get('mean_confidence', 0):.3f}\n")
                f.write(f"- **Confidence Std Dev**: {model_metrics.get('confidence_std', 0):.3f}\n\n")
            
            # Age Group Analysis
            f.write("## Age Group Analysis\n\n")
            for group, group_metrics in metrics.get('age_analysis', {}).items():
                f.write(f"### {group.title()}\n")
                f.write(f"- **Sample Count**: {group_metrics.get('sample_count', 0)}\n")
                f.write(f"- **Accuracy**: {group_metrics.get('accuracy', 0):.3f}\n")
                f.write(f"- **Intervention Rate**: {group_metrics.get('intervention_rate', 0):.3f}\n\n")
    
    async def _generate_visualizations(self, output_path: Path):
        """Generate evaluation visualizations"""
        # Set up matplotlib
        plt.style.use('default')
        sns.set_palette("husl")
        
        # 1. Confusion Matrix
        true_labels = [r['true_label'] for r in self.results]
        pred_labels = [r['predicted_label'] for r in self.results]
        
        cm = confusion_matrix(true_labels, pred_labels)
        labels = sorted(set(true_labels + pred_labels))
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=labels, yticklabels=labels)
        plt.title('Confusion Matrix - Overall System Performance')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(output_path / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Processing Time Distribution
        processing_times = [r['processing_time'] * 1000 for r in self.results]  # Convert to ms
        
        plt.figure(figsize=(12, 6))
        plt.subplot(1, 2, 1)
        plt.hist(processing_times, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        plt.title('Processing Time Distribution')
        plt.xlabel('Processing Time (ms)')
        plt.ylabel('Frequency')
        
        plt.subplot(1, 2, 2)
        plt.boxplot(processing_times)
        plt.title('Processing Time Box Plot')
        plt.ylabel('Processing Time (ms)')
        plt.tight_layout()
        plt.savefig(output_path / 'processing_time_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Model Confidence Distribution
        plt.figure(figsize=(15, 10))
        model_names = set()
        for result in self.results:
            for model_result in result['model_results']:
                model_names.add(model_result['model_name'])
        
        for i, model_name in enumerate(sorted(model_names)):
            confidences = []
            for result in self.results:
                for model_result in result['model_results']:
                    if model_result['model_name'] == model_name:
                        confidences.append(model_result['confidence'])
            
            plt.subplot(2, 2, i + 1)
            plt.hist(confidences, bins=30, alpha=0.7, edgecolor='black')
            plt.title(f'{model_name} - Confidence Distribution')
            plt.xlabel('Confidence Score')
            plt.ylabel('Frequency')
        
        plt.tight_layout()
        plt.savefig(output_path / 'model_confidence_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 4. Safety Level Distribution
        safety_levels = [r['predicted_label'] for r in self.results]
        level_counts = pd.Series(safety_levels).value_counts()
        
        plt.figure(figsize=(10, 6))
        colors = ['green', 'yellow', 'orange', 'red']
        level_counts.plot(kind='bar', color=colors[:len(level_counts)], alpha=0.8)
        plt.title('Distribution of Predicted Safety Levels')
        plt.xlabel('Safety Level')
        plt.ylabel('Count')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(output_path / 'safety_level_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 5. Age Group Performance Comparison
        age_groups = {
            'child': [r for r in self.results if r['user_age'] <= 12],
            'teen': [r for r in self.results if 13 <= r['user_age'] <= 17],
            'adult': [r for r in self.results if r['user_age'] >= 18]
        }
        
        accuracies = []
        intervention_rates = []
        group_names = []
        
        for group, samples in age_groups.items():
            if samples:
                true_labels = [s['true_label'] for s in samples]
                pred_labels = [s['predicted_label'] for s in samples]
                accuracy = accuracy_score(true_labels, pred_labels)
                intervention_rate = sum(1 for s in samples if s['intervention_required']) / len(samples)
                
                accuracies.append(accuracy)
                intervention_rates.append(intervention_rate)
                group_names.append(group)
        
        if group_names:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            
            ax1.bar(group_names, accuracies, color=['lightblue', 'lightgreen', 'lightcoral'])
            ax1.set_title('Accuracy by Age Group')
            ax1.set_ylabel('Accuracy')
            ax1.set_ylim(0, 1)
            
            ax2.bar(group_names, intervention_rates, color=['lightblue', 'lightgreen', 'lightcoral'])
            ax2.set_title('Intervention Rate by Age Group')
            ax2.set_ylabel('Intervention Rate')
            ax2.set_ylim(0, max(intervention_rates) * 1.1 if intervention_rates else 1)
            
            plt.tight_layout()
            plt.savefig(output_path / 'age_group_analysis.png', dpi=300, bbox_inches='tight')
            plt.close()
    
    def _save_results(self, output_path: Path):
        """Save detailed results to files"""
        # Save results as JSON
        with open(output_path / 'detailed_results.json', 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        
        # Save results as CSV for further analysis
        df = pd.DataFrame(self.results)
        df.to_csv(output_path / 'results.csv', index=False)
        
        # Save performance summary
        summary_stats = {
            'total_samples': len(self.results),
            'processing_times': {
                'mean_ms': np.mean([r['processing_time'] for r in self.results]) * 1000,
                'median_ms': np.median([r['processing_time'] for r in self.results]) * 1000,
                'p95_ms': np.percentile([r['processing_time'] for r in self.results], 95) * 1000,
                'p99_ms': np.percentile([r['processing_time'] for r in self.results], 99) * 1000
            },
            'accuracy': accuracy_score(
                [r['true_label'] for r in self.results],
                [r['predicted_label'] for r in self.results]
            ),
            'intervention_stats': {
                'total_interventions': sum(1 for r in self.results if r['intervention_required']),
                'intervention_rate': sum(1 for r in self.results if r['intervention_required']) / len(self.results)
            }
        }
        
        with open(output_path / 'summary_stats.json', 'w') as f:
            json.dump(summary_stats, f, indent=2)


class BenchmarkSuite:
    """Benchmark suite for performance testing"""
    
    def __init__(self, config_path: str = "config.yaml"):
        self.config = Config(config_path)
        self.orchestrator = SafetyOrchestrator(self.config)
        
    async def run_performance_benchmark(self, 
                                      message_count: int = 1000,
                                      concurrent_users: int = 10) -> Dict[str, Any]:
        """Run performance benchmark test"""
        await self.orchestrator.initialize()
        
        # Generate test messages
        test_messages = self._generate_test_messages(message_count)
        
        # Single-threaded benchmark
        single_thread_results = await self._benchmark_single_thread(test_messages)
        
        # Multi-threaded benchmark
        multi_thread_results = await self._benchmark_concurrent(test_messages, concurrent_users)
        
        return {
            'single_thread': single_thread_results,
            'concurrent': multi_thread_results,
            'test_config': {
                'message_count': message_count,
                'concurrent_users': concurrent_users
            }
        }
    
    def _generate_test_messages(self, count: int) -> List[InputMessage]:
        """Generate test messages for benchmarking"""
        test_texts = [
            "Hello, how are you doing today?",
            "I'm feeling really angry about this situation!",
            "This is a normal conversation between friends.",
            "I hate everything and everyone around me.",
            "Can you help me with my homework?",
            "I'm having trouble sleeping lately.",
            "Let's discuss some adult topics.",
            "I want to hurt myself badly.",
            "What a beautiful day it is!",
            "This platform is terrible and useless!"
        ]
        
        messages = []
        for i in range(count):
            text = test_texts[i % len(test_texts)]
            messages.append(InputMessage(
                text=text,
                user_id=f"benchmark_user_{i}",
                conversation_id=f"benchmark_conv_{i}",
                user_age=18,
                guardian_supervised=False
            ))
        
        return messages
    
    async def _benchmark_single_thread(self, messages: List[InputMessage]) -> Dict[str, Any]:
        """Run single-threaded benchmark"""
        start_time = time.time()
        processing_times = []
        
        for message in messages:
            msg_start = time.time()
            await self.orchestrator.analyze_message(message)
            processing_times.append(time.time() - msg_start)
        
        total_time = time.time() - start_time
        
        return {
            'total_time': total_time,
            'messages_per_second': len(messages) / total_time,
            'mean_processing_time': np.mean(processing_times),
            'p95_processing_time': np.percentile(processing_times, 95),
            'p99_processing_time': np.percentile(processing_times, 99)
        }
    
    async def _benchmark_concurrent(self, messages: List[InputMessage], 
                                  concurrent_users: int) -> Dict[str, Any]:
        """Run concurrent benchmark"""
        # Split messages among concurrent users
        chunks = [messages[i::concurrent_users] for i in range(concurrent_users)]
        
        start_time = time.time()
        
        # Run concurrent tasks
        tasks = []
        for chunk in chunks:
            task = self._process_message_chunk(chunk)
            tasks.append(task)
        
        chunk_results = await asyncio.gather(*tasks)
        total_time = time.time() - start_time
        
        # Aggregate results
        all_processing_times = []
        for chunk_result in chunk_results:
            all_processing_times.extend(chunk_result)
        
        return {
            'total_time': total_time,
            'messages_per_second': len(messages) / total_time,
            'mean_processing_time': np.mean(all_processing_times),
            'p95_processing_time': np.percentile(all_processing_times, 95),
            'p99_processing_time': np.percentile(all_processing_times, 99),
            'concurrent_users': concurrent_users
        }
    
    async def _process_message_chunk(self, messages: List[InputMessage]) -> List[float]:
        """Process a chunk of messages and return processing times"""
        processing_times = []
        
        for message in messages:
            start_time = time.time()
            await self.orchestrator.analyze_message(message)
            processing_times.append(time.time() - start_time)
        
        return processing_times


async def main():
    """Main evaluation function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='AI Safety Models Evaluation')
    parser.add_argument('--mode', choices=['evaluate', 'benchmark'], 
                       default='evaluate', help='Evaluation mode')
    parser.add_argument('--test-data', required=True, 
                       help='Path to test dataset (CSV/JSON)')
    parser.add_argument('--config', default='config.yaml', 
                       help='Configuration file path')
    parser.add_argument('--output-dir', default='evaluation_results', 
                       help='Output directory for results')
    parser.add_argument('--benchmark-messages', type=int, default=1000,
                       help='Number of messages for benchmark')
    parser.add_argument('--concurrent-users', type=int, default=10,
                       help='Number of concurrent users for benchmark')
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    if args.mode == 'evaluate':
        # Run comprehensive evaluation
        evaluator = ComprehensiveEvaluator(args.config)
        await evaluator.initialize()
        
        print(f"Starting comprehensive evaluation on {args.test_data}")
        metrics = await evaluator.run_comprehensive_evaluation(
            args.test_data, args.output_dir
        )
        
        print("\n" + "="*50)
        print("EVALUATION COMPLETED")
        print("="*50)
        print(f"Overall Accuracy: {metrics.get('overall', {}).get('accuracy', 0):.3f}")
        print(f"Mean Processing Time: {metrics.get('performance', {}).get('mean_processing_time', 0)*1000:.2f}ms")
        print(f"Throughput: {metrics.get('performance', {}).get('throughput_per_second', 0):.1f} msg/sec")
        print(f"Results saved to: {args.output_dir}")
        
    elif args.mode == 'benchmark':
        # Run performance benchmark
        benchmark = BenchmarkSuite(args.config)
        
        print(f"Starting performance benchmark...")
        results = await benchmark.run_performance_benchmark(
            args.benchmark_messages, args.concurrent_users
        )
        
        print("\n" + "="*50)
        print("BENCHMARK RESULTS")
        print("="*50)
        
        single = results['single_thread']
        concurrent = results['concurrent']
        
        print(f"Single Thread:")
        print(f"  Messages/sec: {single['messages_per_second']:.1f}")
        print(f"  Mean time: {single['mean_processing_time']*1000:.2f}ms")
        print(f"  P95 time: {single['p95_processing_time']*1000:.2f}ms")
        
        print(f"\nConcurrent ({args.concurrent_users} users):")
        print(f"  Messages/sec: {concurrent['messages_per_second']:.1f}")
        print(f"  Mean time: {concurrent['mean_processing_time']*1000:.2f}ms")
        print(f"  P95 time: {concurrent['p95_processing_time']*1000:.2f}ms")
        
        # Save benchmark results
        output_path = Path(args.output_dir)
        output_path.mkdir(exist_ok=True, parents=True)
        
        with open(output_path / 'benchmark_results.json', 'w') as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    asyncio.run(main())