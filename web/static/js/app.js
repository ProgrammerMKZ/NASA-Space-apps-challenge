// Exoplanet Detection Web App JavaScript

class ExoplanetApp {
    constructor() {
        this.availableModels = [];
        this.modelStats = {};
        this.init();
    }

    async init() {
        await this.loadModels();
        this.setupEventListeners();
        this.updateModelComposition();
        this.updateFeatureImportance();
    }

    async loadModels() {
        try {
            const response = await fetch('/api/models');
            const data = await response.json();
            this.availableModels = data.models;
            this.modelStats = data.stats;
            this.displayModelInfo();
        } catch (error) {
            console.error('Error loading models:', error);
            this.displayError('Failed to load models. Please ensure models are trained.');
        }
    }

    displayModelInfo() {
        const modelInfo = document.getElementById('model-info');
        const loading = modelInfo.querySelector('.loading');
        
        if (loading) loading.style.display = 'none';

        if (this.availableModels.length === 0) {
            modelInfo.innerHTML = `
                <div class="alert alert-warning">
                    <i class="fas fa-exclamation-triangle"></i>
                    No trained models found. Please run the training script first.
                </div>
            `;
            return;
        }

        let html = '<div class="row">';
        
        this.availableModels.forEach(model => {
            const stats = this.modelStats[model] || {};
            const modelTypes = stats.model_types || [];
            const nModels = stats.n_models || 0;

            html += `
                <div class="col-md-4 mb-3">
                    <div class="card h-100">
                        <div class="card-body text-center">
                            <h6 class="card-title text-uppercase">${model}</h6>
                            <p class="text-muted mb-2">${nModels} ensemble models</p>
                            <div class="small">
                                ${modelTypes.map(type => `<span class="badge bg-secondary me-1">${type}</span>`).join('')}
                            </div>
                        </div>
                    </div>
                </div>
            `;
        });
        
        html += '</div>';
        modelInfo.innerHTML = html;
    }

    setupEventListeners() {
        // Single prediction form
        document.getElementById('prediction-form').addEventListener('submit', (e) => {
            e.preventDefault();
            this.makePrediction();
        });

        // Batch analysis form
        document.getElementById('batch-form').addEventListener('submit', (e) => {
            e.preventDefault();
            this.makeBatchPrediction();
        });

        // Model selection change
        document.getElementById('model-select').addEventListener('change', () => {
            this.updateModelComposition();
            this.updateFeatureImportance();
        });
    }

    async makePrediction() {
        const model = document.getElementById('model-select').value;
        const features = this.collectFeatures();
        
        const resultDiv = document.getElementById('prediction-result');
        resultDiv.style.display = 'block';
        resultDiv.innerHTML = '<div class="text-center"><i class="fas fa-spinner fa-spin"></i> Analyzing...</div>';

        try {
            const response = await fetch('/api/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    model: model,
                    features: features
                })
            });

            const result = await response.json();
            
            if (response.ok) {
                this.displayPredictionResult(result);
            } else {
                throw new Error(result.error || 'Prediction failed');
            }
        } catch (error) {
            this.displayError('Prediction failed: ' + error.message, resultDiv);
        }
    }

    collectFeatures() {
        const features = {};
        
        // Map form fields to feature names
        const fieldMapping = {
            'period': ['koi_period', 'pl_orbper'],
            'duration': ['koi_duration', 'pl_trandur'],
            'depth': ['koi_depth', 'pl_trandep'],
            'radius': ['koi_prad', 'pl_rade'],
            'temperature': ['koi_teq', 'pl_teq'],
            'insolation': ['koi_insol', 'pl_insol'],
            'impact': ['koi_impact', 'pl_imppar'],
            'magnitude': ['koi_kepmag', 'st_tmag']
        };

        Object.entries(fieldMapping).forEach(([fieldId, featureNames]) => {
            const value = document.getElementById(fieldId).value;
            if (value) {
                featureNames.forEach(name => {
                    features[name] = parseFloat(value);
                });
            }
        });

        return features;
    }

    displayPredictionResult(result) {
        const resultDiv = document.getElementById('prediction-result');
        
        const confidence = result.confidence * 100;
        const predictionClass = result.prediction_label;
        
        let alertClass = 'alert-info';
        let icon = 'fas fa-question-circle';
        
        if (predictionClass === 'CONFIRMED') {
            alertClass = 'alert-success';
            icon = 'fas fa-check-circle';
        } else if (predictionClass === 'FALSE_POSITIVE') {
            alertClass = 'alert-danger';
            icon = 'fas fa-times-circle';
        } else if (predictionClass === 'CANDIDATE') {
            alertClass = 'alert-warning';
            icon = 'fas fa-exclamation-circle';
        }

        let probabilitiesHtml = '';
        Object.entries(result.probabilities).forEach(([className, prob]) => {
            const percentage = (prob * 100).toFixed(1);
            probabilitiesHtml += `
                <div class="d-flex justify-content-between align-items-center mb-2">
                    <span>${className}</span>
                    <div class="d-flex align-items-center">
                        <div class="progress me-2" style="width: 100px; height: 20px;">
                            <div class="progress-bar" style="width: ${percentage}%"></div>
                        </div>
                        <span class="small">${percentage}%</span>
                    </div>
                </div>
            `;
        });

        resultDiv.innerHTML = `
            <div class="alert ${alertClass} mt-4">
                <h5><i class="${icon}"></i> Prediction Result</h5>
                <div class="row">
                    <div class="col-md-6">
                        <h6>Classification: <strong>${predictionClass}</strong></h6>
                        <p>Confidence: <strong>${confidence.toFixed(1)}%</strong></p>
                    </div>
                    <div class="col-md-6">
                        <h6>Class Probabilities:</h6>
                        ${probabilitiesHtml}
                    </div>
                </div>
            </div>
        `;
    }

    async makeBatchPrediction() {
        const model = document.getElementById('batch-model-select').value;
        const fileInput = document.getElementById('csv-file');
        const file = fileInput.files[0];

        if (!file) {
            alert('Please select a CSV file');
            return;
        }

        const resultDiv = document.getElementById('batch-result');
        resultDiv.style.display = 'block';
        resultDiv.innerHTML = '<div class="text-center"><i class="fas fa-spinner fa-spin"></i> Processing batch...</div>';

        const formData = new FormData();
        formData.append('file', file);
        formData.append('model', model);

        try {
            const response = await fetch('/api/batch_predict', {
                method: 'POST',
                body: formData
            });

            const result = await response.json();
            
            if (response.ok) {
                this.displayBatchResult(result);
            } else {
                throw new Error(result.error || 'Batch prediction failed');
            }
        } catch (error) {
            this.displayError('Batch prediction failed: ' + error.message, resultDiv);
        }
    }

    displayBatchResult(result) {
        const resultDiv = document.getElementById('batch-result');
        const summary = result.summary;
        
        let summaryHtml = '<div class="row">';
        Object.entries(summary.predictions_by_class).forEach(([className, count]) => {
            summaryHtml += `
                <div class="col-md-4 text-center">
                    <div class="card">
                        <div class="card-body">
                            <h5 class="card-title">${count}</h5>
                            <p class="card-text">${className}</p>
                        </div>
                    </div>
                </div>
            `;
        });
        summaryHtml += '</div>';

        // Create results table
        let tableHtml = `
            <div class="table-responsive mt-4">
                <table class="table table-striped">
                    <thead>
                        <tr>
                            <th>Row</th>
                            <th>Prediction</th>
                            <th>Confidence</th>
                            <th>Probabilities</th>
                        </tr>
                    </thead>
                    <tbody>
        `;

        result.results.slice(0, 100).forEach(row => { // Show first 100 results
            const probabilities = Object.entries(row.probabilities)
                .map(([cls, prob]) => `${cls}: ${(prob * 100).toFixed(1)}%`)
                .join(', ');
            
            tableHtml += `
                <tr>
                    <td>${row.row + 1}</td>
                    <td><span class="badge bg-primary">${row.prediction_label}</span></td>
                    <td>${(row.confidence * 100).toFixed(1)}%</td>
                    <td class="small">${probabilities}</td>
                </tr>
            `;
        });

        tableHtml += '</tbody></table></div>';

        if (result.results.length > 100) {
            tableHtml += `<p class="text-muted">Showing first 100 of ${result.results.length} results.</p>`;
        }

        resultDiv.innerHTML = `
            <div class="alert alert-success mt-4">
                <h5><i class="fas fa-chart-bar"></i> Batch Analysis Complete</h5>
                <p>Processed ${summary.total_samples} samples</p>
                ${summaryHtml}
                ${tableHtml}
            </div>
        `;
    }

    async updateModelComposition() {
        const model = document.getElementById('model-select').value;
        
        try {
            const response = await fetch(`/api/model_performance/${model}`);
            const data = await response.json();
            
            if (response.ok) {
                const plotData = [{
                    labels: data.model_composition.labels,
                    values: data.model_composition.values,
                    type: 'pie',
                    textinfo: 'label+percent',
                    textposition: 'outside'
                }];

                const layout = {
                    title: `${model.toUpperCase()} Model Composition`,
                    showlegend: true,
                    height: 400
                };

                Plotly.newPlot('model-composition-plot', plotData, layout);
            }
        } catch (error) {
            console.error('Error updating model composition:', error);
        }
    }

    async updateFeatureImportance() {
        const model = document.getElementById('model-select').value;
        
        try {
            const response = await fetch(`/api/feature_importance/${model}`);
            const data = await response.json();
            
            if (response.ok) {
                const features = data.features.slice(0, 15); // Top 15 features
                
                const plotData = [{
                    x: features.map(f => f.importance),
                    y: features.map(f => f.name),
                    type: 'bar',
                    orientation: 'h',
                    marker: {
                        color: 'rgba(102, 126, 234, 0.8)'
                    }
                }];

                const layout = {
                    title: `${model.toUpperCase()} Feature Importance`,
                    xaxis: { title: 'Importance' },
                    yaxis: { title: 'Features' },
                    height: 500,
                    margin: { l: 150 }
                };

                Plotly.newPlot('feature-importance-plot', plotData, layout);
            }
        } catch (error) {
            console.error('Error updating feature importance:', error);
        }
    }

    displayError(message, container = null) {
        const errorHtml = `
            <div class="alert alert-danger">
                <i class="fas fa-exclamation-triangle"></i> ${message}
            </div>
        `;
        
        if (container) {
            container.innerHTML = errorHtml;
        } else {
            console.error(message);
        }
    }
}

// Initialize the app when the page loads
document.addEventListener('DOMContentLoaded', () => {
    new ExoplanetApp();
});