const API_URL = 'http://localhost:5000/api';

let analysisHistory = {
    positive: 0,
    negative: 0
};

// Theme toggle
function toggleTheme() {
    const body = document.body;
    const themeBtn = document.getElementById('themeBtn');
    
    if (body.getAttribute('data-theme') === 'light') {
        body.removeAttribute('data-theme');
        themeBtn.textContent = '🌙';
    } else {
        body.setAttribute('data-theme', 'light');
        themeBtn.textContent = '☀️';
    }
}

// Tab switching
function showTab(tabName) {
    const tabs = document.querySelectorAll('.tab');
    const contents = document.querySelectorAll('.tab-content');
    
    tabs.forEach(tab => tab.classList.remove('active'));
    contents.forEach(content => content.classList.remove('active'));
    
    event.target.classList.add('active');
    document.getElementById(`${tabName}-tab`).classList.add('active');
    
    if (tabName === 'dashboard') {
        updateDashboard();
    }
}

// Character counter
document.getElementById('reviewText')?.addEventListener('input', function() {
    const count = this.value.length;
    document.getElementById('charCount').textContent = count;
});

// Single review analysis
async function analyzeSingle() {
    const text = document.getElementById('reviewText').value.trim();
    
    if (!text) {
        alert('Please enter a review!');
        return;
    }
    
    const analyzeText = document.getElementById('analyzeText');
    const spinner = document.getElementById('loadingSpinner');
    const resultCard = document.getElementById('result');
    
    analyzeText.classList.add('hidden');
    spinner.classList.remove('hidden');
    resultCard.classList.add('hidden');
    
    try {
        const response = await fetch(`${API_URL}/predict`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ text })
        });
        
        const data = await response.json();
        
        if (response.ok) {
            displayResult(data);
            
            // Update history
            if (data.sentiment === 'Positive') {
                analysisHistory.positive++;
            } else {
                analysisHistory.negative++;
            }
        } else {
            alert('Error: ' + data.error);
        }
    } catch (error) {
        alert('Failed to connect to server. Make sure the backend is running!');
        console.error(error);
    } finally {
        analyzeText.classList.remove('hidden');
        spinner.classList.add('hidden');
    }
}

function displayResult(data) {
    const resultCard = document.getElementById('result');
    const emoji = document.getElementById('resultEmoji');
    const label = document.getElementById('resultLabel');
    const confidenceFill = document.getElementById('confidenceFill');
    const confidenceScore = document.getElementById('confidenceScore');
    
    emoji.textContent = data.emoji;
    label.textContent = data.sentiment;
    label.style.color = data.sentiment === 'Positive' ? 'var(--positive)' : 'var(--negative)';
    confidenceFill.style.width = data.confidence + '%';
    confidenceScore.textContent = data.confidence;
    
    resultCard.classList.remove('hidden');
}

// Batch analysis
async function analyzeBatch() {
    const text = document.getElementById('batchText').value.trim();
    
    if (!text) {
        alert('Please enter reviews!');
        return;
    }
    
    const reviews = text.split('\n').filter(r => r.trim());
    
    if (reviews.length === 0) {
        alert('No valid reviews found!');
        return;
    }
    
    const batchTextEl = document.getElementById('batchText');
    const spinner = document.getElementById('batchSpinner');
    const resultsDiv = document.getElementById('batchResults');
    
    batchTextEl.classList.add('hidden');
    spinner.classList.remove('hidden');
    resultsDiv.classList.add('hidden');
    
    try {
        const response = await fetch(`${API_URL}/batch-predict`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ reviews })
        });
        
        const data = await response.json();
        
        if (response.ok) {
            displayBatchResults(data);
            
            // Update history
            analysisHistory.positive += data.stats.positive;
            analysisHistory.negative += data.stats.negative;
        } else {
            alert('Error: ' + data.error);
        }
    } catch (error) {
        alert('Failed to connect to server. Make sure the backend is running!');
        console.error(error);
    } finally {
        batchTextEl.classList.remove('hidden');
        spinner.classList.add('hidden');
    }
}

function displayBatchResults(data) {
    document.getElementById('positiveCount').textContent = data.stats.positive;
    document.getElementById('negativeCount').textContent = data.stats.negative;
    document.getElementById('totalCount').textContent = data.stats.total;
    
    const resultsList = document.getElementById('batchResultsList');
    resultsList.innerHTML = '';
    
    data.results.forEach((result, index) => {
        const item = document.createElement('div');
        item.className = `result-item ${result.sentiment.toLowerCase()}`;
        item.innerHTML = `
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div style="flex: 1;">
                    <strong>Review ${index + 1}:</strong> ${result.text}
                </div>
                <div style="text-align: right; margin-left: 20px;">
                    <div style="font-size: 1.5rem;">${result.sentiment === 'Positive' ? '😊' : '😡'}</div>
                    <div style="color: var(--text-secondary);">${result.confidence}%</div>
                </div>
            </div>
        `;
        resultsList.appendChild(item);
    });
    
    document.getElementById('batchResults').classList.remove('hidden');
}

// Dashboard
let pieChart, barChart;

function updateDashboard() {
    const total = analysisHistory.positive + analysisHistory.negative;
    
    if (total === 0) {
        return;
    }
    
    // Pie Chart
    const pieCtx = document.getElementById('pieChart').getContext('2d');
    if (pieChart) {
        pieChart.destroy();
    }
    
    pieChart = new Chart(pieCtx, {
        type: 'pie',
        data: {
            labels: ['Positive 😊', 'Negative 😡'],
            datasets: [{
                data: [analysisHistory.positive, analysisHistory.negative],
                backgroundColor: ['#10b981', '#ef4444']
            }]
        },
        options: {
            responsive: true,
            plugins: {
                title: {
                    display: true,
                    text: 'Sentiment Distribution',
                    color: getComputedStyle(document.body).getPropertyValue('--text-primary'),
                    font: { size: 18 }
                },
                legend: {
                    labels: {
                        color: getComputedStyle(document.body).getPropertyValue('--text-primary')
                    }
                }
            }
        }
    });
    
    // Bar Chart
    const barCtx = document.getElementById('barChart').getContext('2d');
    if (barChart) {
        barChart.destroy();
    }
    
    barChart = new Chart(barCtx, {
        type: 'bar',
        data: {
            labels: ['Positive', 'Negative'],
            datasets: [{
                label: 'Count',
                data: [analysisHistory.positive, analysisHistory.negative],
                backgroundColor: ['#10b981', '#ef4444']
            }]
        },
        options: {
            responsive: true,
            plugins: {
                title: {
                    display: true,
                    text: 'Analysis Summary',
                    color: getComputedStyle(document.body).getPropertyValue('--text-primary'),
                    font: { size: 18 }
                },
                legend: {
                    labels: {
                        color: getComputedStyle(document.body).getPropertyValue('--text-primary')
                    }
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    ticks: {
                        color: getComputedStyle(document.body).getPropertyValue('--text-primary')
                    },
                    grid: {
                        color: getComputedStyle(document.body).getPropertyValue('--border')
                    }
                },
                x: {
                    ticks: {
                        color: getComputedStyle(document.body).getPropertyValue('--text-primary')
                    },
                    grid: {
                        color: getComputedStyle(document.body).getPropertyValue('--border')
                    }
                }
            }
        }
    });
}
