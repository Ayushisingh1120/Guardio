// ==========================================================================
// GUARDIO — Real-Time Inference Engine & Stream Simulator
// Author: Ayushi Singh
// Stack: Python, Scikit-learn, SMOTE, JavaScript Client Engine
// ==========================================================================

let modelData = null;
let streamInterval = null;
let streamRunning = true;
let totalScanned = 1240;
let approvedCount = 1205;
let blockedCount = 35;
let preventedLoss = 42850.00;

document.addEventListener('DOMContentLoaded', async () => {
    // Initialize Lucide icons if loaded
    if (typeof lucide !== 'undefined') {
        lucide.createIcons();
    }

    // Load Model Metadata
    try {
        const response = await fetch('model_metadata.json');
        if (response.ok) {
            modelData = await response.json();
            console.log("Loaded model_metadata.json successfully");
        } else {
            throw new Error("Local fetch failed");
        }
    } catch (e) {
        console.warn("Falling back to embedded weights:", e);
        modelData = window.EMBEDDED_MODEL_DATA;
    }

    // Initialize UI
    initPresets();
    setupSliderListeners();
    updateInference();
    startLiveStream();
});

// Calculate Logistic Regression inference: sigma(w^T * scaled(x) + b)
function runInference(features) {
    if (!modelData) return { probability: 0, prediction: 0, riskLevel: 'Low' };

    const featureNames = modelData.feature_names;
    const coefs = modelData.coefficients;
    const intercept = modelData.intercept;
    const mean = modelData.scaler.mean;
    const scale = modelData.scaler.scale;
    const threshold = modelData.threshold || 0.36;

    let z = intercept;
    let contributions = [];

    for (let i = 0; i < featureNames.length; i++) {
        const name = featureNames[i];
        const rawVal = features[name] !== undefined ? features[name] : 0.0;
        // Standard scale: (x - mean) / scale
        const scaledVal = (rawVal - mean[i]) / (scale[i] || 1.0);
        const term = coefs[i] * scaledVal;
        z += term;

        if (Math.abs(term) > 0.05) {
            contributions.push({
                feature: name,
                contribution: term,
                val: rawVal
            });
        }
    }

    // Sigmoid function
    const probability = 1 / (1 + Math.exp(-z));
    const isFraud = probability >= threshold;

    let riskLevel = 'Legitimate';
    let badgeClass = 'badge-legit';
    let recommendation = 'Approved: Normal consumer spending pattern.';

    if (probability >= 0.70) {
        riskLevel = 'High-Risk Fraud';
        badgeClass = 'badge-danger';
        recommendation = 'Blocked: Immediate payment declined. Card marked for security review.';
    } else if (probability >= threshold) {
        riskLevel = 'Suspicious Activity';
        badgeClass = 'badge-warning';
        recommendation = 'Flagged: Triggered Step-up Authentication (SMS/App 2FA verification).';
    }

    // Sort contributions by positive fraud risk
    contributions.sort((a, b) => b.contribution - a.contribution);

    return {
        probability: probability,
        prediction: isFraud ? 1 : 0,
        riskLevel: riskLevel,
        badgeClass: badgeClass,
        recommendation: recommendation,
        topRisks: contributions.slice(0, 4)
    };
}

// Read current UI sliders & inputs
function getCurrentFeaturesFromUI() {
    const amount = parseFloat(document.getElementById('input-amount').value) || 25.0;
    const time = parseFloat(document.getElementById('input-time').value) || 45000.0;
    
    const v4 = parseFloat(document.getElementById('slider-v4').value) || 0;
    const v10 = parseFloat(document.getElementById('slider-v10').value) || 0;
    const v11 = parseFloat(document.getElementById('slider-v11').value) || 0;
    const v12 = parseFloat(document.getElementById('slider-v12').value) || 0;
    const v14 = parseFloat(document.getElementById('slider-v14').value) || 0;
    const v17 = parseFloat(document.getElementById('slider-v17').value) || 0;

    let features = {};
    if (modelData && modelData.feature_names) {
        modelData.feature_names.forEach(f => features[f] = 0.0);
    }

    features['Amount'] = amount;
    features['Time'] = time;
    features['V4'] = v4;
    features['V10'] = v10;
    features['V11'] = v11;
    features['V12'] = v12;
    features['V14'] = v14;
    features['V17'] = v17;

    return features;
}

// Update the real-time prediction card
function updateInference() {
    const features = getCurrentFeaturesFromUI();
    const result = runInference(features);

    const probPct = (result.probability * 100).toFixed(1);
    
    const probNumber = document.getElementById('gauge-number');
    const probBar = document.getElementById('gauge-fill');
    const riskBadge = document.getElementById('risk-badge');
    const riskDesc = document.getElementById('risk-recommendation');
    const topFactorsList = document.getElementById('top-factors-list');

    if (probNumber) probNumber.textContent = `${probPct}%`;
    if (probBar) {
        probBar.style.width = `${Math.min(probPct, 100)}%`;
        if (result.probability >= 0.70) {
            probBar.style.backgroundColor = '#ef4444';
        } else if (result.probability >= (modelData?.threshold || 0.36)) {
            probBar.style.backgroundColor = '#f59e0b';
        } else {
            probBar.style.backgroundColor = '#10b981';
        }
    }

    if (riskBadge) {
        riskBadge.className = `status-pill ${result.badgeClass}`;
        riskBadge.innerHTML = `<span class="indicator-dot"></span> ${result.riskLevel}`;
    }

    if (riskDesc) {
        riskDesc.textContent = result.recommendation;
    }

    if (topFactorsList) {
        topFactorsList.innerHTML = '';
        if (result.topRisks && result.topRisks.length > 0) {
            result.topRisks.forEach(item => {
                const li = document.createElement('li');
                const isPositive = item.contribution > 0;
                li.innerHTML = `
                    <span class="factor-name font-mono">${item.feature}</span>
                    <span class="factor-val font-mono">${item.val.toFixed(2)}</span>
                    <span class="factor-impact ${isPositive ? 'text-danger' : 'text-success'} font-mono">
                        ${isPositive ? '+' : ''}${item.contribution.toFixed(2)}
                    </span>
                `;
                topFactorsList.appendChild(li);
            });
        }
    }
}

// Slider listeners
function setupSliderListeners() {
    const sliders = ['input-amount', 'input-time', 'slider-v4', 'slider-v10', 'slider-v11', 'slider-v12', 'slider-v14', 'slider-v17'];
    
    sliders.forEach(id => {
        const el = document.getElementById(id);
        if (el) {
            el.addEventListener('input', () => {
                const label = document.getElementById(`${id}-val`);
                if (label) {
                    if (id === 'input-amount') {
                        label.textContent = `$${parseFloat(el.value).toFixed(2)}`;
                    } else if (id === 'input-time') {
                        label.textContent = `${(parseFloat(el.value) / 3600).toFixed(1)} hrs`;
                    } else {
                        label.textContent = parseFloat(el.value).toFixed(2);
                    }
                }
                updateInference();
            });
        }
    });
}

// Quick presets buttons
function initPresets() {
    const presetButtons = document.querySelectorAll('.preset-btn');
    presetButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            presetButtons.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');

            const presetType = btn.getAttribute('data-preset');
            loadPreset(presetType);
        });
    });
}

function loadPreset(type) {
    let vals = {
        amount: 25.0,
        time: 42000,
        v4: 0.1,
        v10: -0.2,
        v11: 0.1,
        v12: 0.0,
        v14: -0.1,
        v17: 0.2
    };

    if (type === 'normal-grocery') {
        vals = { amount: 18.50, time: 34200, v4: -0.2, v10: 0.1, v11: -0.1, v12: 0.3, v14: 0.2, v17: 0.1 };
    } else if (type === 'normal-tech') {
        vals = { amount: 489.00, time: 51200, v4: 0.4, v10: -0.3, v11: 0.2, v12: -0.1, v14: 0.1, v17: -0.2 };
    } else if (type === 'suspicious-voucher') {
        vals = { amount: 420.00, time: 89100, v4: 1.8, v10: -1.3, v11: 1.5, v12: -1.9, v14: -2.1, v17: -1.6 };
    } else if (type === 'fraud-drain') {
        vals = { amount: 1950.00, time: 104500, v4: 3.4, v10: -2.8, v11: 2.9, v12: -3.8, v14: -4.5, v17: -3.6 };
    }

    setUIValues(vals);
    updateInference();
}

function setUIValues(vals) {
    const map = {
        'input-amount': vals.amount,
        'input-time': vals.time,
        'slider-v4': vals.v4,
        'slider-v10': vals.v10,
        'slider-v11': vals.v11,
        'slider-v12': vals.v12,
        'slider-v14': vals.v14,
        'slider-v17': vals.v17
    };

    for (let id in map) {
        const el = document.getElementById(id);
        if (el) {
            el.value = map[id];
            const label = document.getElementById(`${id}-val`);
            if (label) {
                if (id === 'input-amount') label.textContent = `$${map[id].toFixed(2)}`;
                else if (id === 'input-time') label.textContent = `${(map[id] / 3600).toFixed(1)} hrs`;
                else label.textContent = map[id].toFixed(2);
            }
        }
    }
}

// Live Simulated SOC Stream
function startLiveStream() {
    const streamFeed = document.getElementById('stream-feed');
    if (!streamFeed) return;

    const samplePool = [
        { merchant: "Starbucks Coffee", amount: 6.45, isFraud: false },
        { merchant: "Target Superstore", amount: 84.12, isFraud: false },
        { merchant: "Shell Fuel Station", amount: 45.00, isFraud: false },
        { merchant: "Uber Rides", amount: 19.30, isFraud: false },
        { merchant: "Apple Store Online", amount: 249.00, isFraud: false },
        { merchant: "Foreign Crypto Exchange", amount: 850.00, isFraud: true },
        { merchant: "Midnight Gift Card Portal", amount: 300.00, isFraud: true },
        { merchant: "Amazon EU Marketplace", amount: 34.20, isFraud: false },
        { merchant: "Fast Digital ATM Cash-Out", amount: 1500.00, isFraud: true }
    ];

    streamInterval = setInterval(() => {
        if (!streamRunning) return;

        const tx = samplePool[Math.floor(Math.random() * samplePool.length)];
        const row = document.createElement('div');
        row.className = `stream-item ${tx.isFraud ? 'stream-fraud' : 'stream-normal'}`;

        const timeStr = new Date().toLocaleTimeString();
        row.innerHTML = `
            <div class="stream-col-time font-mono">${timeStr}</div>
            <div class="stream-col-merchant">${tx.merchant}</div>
            <div class="stream-col-amount font-mono">$${tx.amount.toFixed(2)}</div>
            <div class="stream-col-status">
                <span class="status-pill ${tx.isFraud ? 'badge-danger' : 'badge-legit'}">
                    ${tx.isFraud ? 'BLOCKED' : 'CLEARED'}
                </span>
            </div>
            <div class="stream-col-lat font-mono">${(Math.random() * 2 + 1.2).toFixed(1)}ms</div>
        `;

        streamFeed.prepend(row);
        if (streamFeed.children.length > 8) {
            streamFeed.removeChild(streamFeed.lastChild);
        }

        totalScanned++;
        if (tx.isFraud) {
            blockedCount++;
            preventedLoss += tx.amount;
        } else {
            approvedCount++;
        }

        const totalEl = document.getElementById('stat-stream-total');
        const approvedEl = document.getElementById('stat-stream-approved');
        const blockedEl = document.getElementById('stat-stream-blocked');
        const savedEl = document.getElementById('stat-stream-saved');

        if (totalEl) totalEl.textContent = totalScanned.toLocaleString();
        if (approvedEl) approvedEl.textContent = approvedCount.toLocaleString();
        if (blockedEl) blockedEl.textContent = blockedCount.toLocaleString();
        if (savedEl) savedEl.textContent = `$${preventedLoss.toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})}`;
    }, 2200);
}

// Fallback embedded weights in case of local file access
window.EMBEDDED_MODEL_DATA = {
    threshold: 0.36,
    feature_names: ['Time','V1','V2','V3','V4','V5','V6','V7','V8','V9','V10','V11','V12','V13','V14','V15','V16','V17','V18','V19','V20','V21','V22','V23','V24','V25','V26','V27','V28','Amount'],
    coefficients: [0.015, -0.04, 0.08, -0.09, 0.52, -0.06, -0.05, -0.11, 0.04, -0.12, -0.42, 0.48, -0.58, -0.07, -0.68, -0.02, -0.32, -0.55, -0.18, 0.06, 0.05, 0.08, 0.02, -0.01, -0.03, 0.04, 0.02, 0.05, 0.02, 0.18],
    intercept: -2.85,
    scaler: {
        mean: [86400, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 68.5],
        scale: [49800, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 65.0]
    }
};
