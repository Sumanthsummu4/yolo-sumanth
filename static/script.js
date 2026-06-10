document.addEventListener('DOMContentLoaded', () => {
    const uploadDropzone  = document.getElementById('uploadDropzone');
    const fileInput       = document.getElementById('fileInput');
    const uploadBtn       = document.getElementById('uploadBtn');
    const loadingSection  = document.getElementById('loading');
    const progressSection = document.getElementById('progressSection');
    const progressBarFill = document.getElementById('progressBarFill');
    const progressPercent = document.getElementById('progressPercent');
    const progressLabel   = document.getElementById('progressLabel');
    const progressSub     = document.getElementById('progressSub');
    const resultSection   = document.getElementById('resultSection');
    const mediaContainer  = document.getElementById('mediaContainer');
    const downloadCsvBtn  = document.getElementById('downloadCsvBtn');

    // ── Trigger file dialog ────────────────────────────────────────────────
    uploadBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        fileInput.click();
    });

    uploadDropzone.addEventListener('click', () => {
        fileInput.click();
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) handleUpload(e.target.files[0]);
    });

    // ── Drag & Drop ────────────────────────────────────────────────────────
    ['dragenter', 'dragover'].forEach(ev => {
        uploadDropzone.addEventListener(ev, (e) => {
            e.preventDefault(); e.stopPropagation();
            uploadDropzone.classList.add('dragover');
        }, false);
    });
    ['dragleave', 'drop'].forEach(ev => {
        uploadDropzone.addEventListener(ev, (e) => {
            e.preventDefault(); e.stopPropagation();
            uploadDropzone.classList.remove('dragover');
        }, false);
    });
    uploadDropzone.addEventListener('drop', (e) => {
        const files = e.dataTransfer.files;
        if (files.length > 0) handleUpload(files[0]);
    });

    // ── Main upload handler ────────────────────────────────────────────────
    function handleUpload(file) {
        const isImage = file.type.startsWith('image/');
        const isVideo = file.type.startsWith('video/');

        if (!isImage && !isVideo) {
            showError('Invalid file format. Please upload an image or video.');
            return;
        }

        const formData = new FormData();
        formData.append('file', file);

        uploadDropzone.classList.add('hidden');
        resultSection.classList.add('hidden');

        if (isVideo) {
            // Show progress bar for video
            progressSection.classList.remove('hidden');
            loadingSection.classList.add('hidden');
            setProgress(0, 1, 'Uploading & starting inference...');
        } else {
            // Simple spinner for images
            loadingSection.classList.remove('hidden');
            progressSection.classList.add('hidden');
        }

        fetch('/upload', { method: 'POST', body: formData })
            .then(res => {
                if (!res.ok) return res.json().then(err => { throw new Error(err.error || 'Server error'); });
                return res.json();
            })
            .then(data => {
                if (data.run_id) {
                    // Video: start listening to SSE progress stream
                    listenProgress(data.run_id);
                } else {
                    // Legacy image response (shouldn't happen with new backend)
                    loadingSection.classList.add('hidden');
                    renderResult(data);
                }
            })
            .catch(err => {
                hideAllLoaders();
                uploadDropzone.classList.remove('hidden');
                showError(err.message);
            });
    }

    // ── SSE progress listener ──────────────────────────────────────────────
    function listenProgress(runId) {
        const evtSource = new EventSource(`/progress/${runId}`);

        evtSource.onmessage = (e) => {
            const data = JSON.parse(e.data);

            if (data.error) {
                evtSource.close();
                hideAllLoaders();
                uploadDropzone.classList.remove('hidden');
                showError(data.error);
                return;
            }

            if (data.status === 'running') {
                const pct = data.total > 0
                    ? Math.round((data.current / data.total) * 100)
                    : 0;
                setProgress(pct, 100,
                    `Processing frame ${data.current} of ${data.total}`);
            }

            if (data.status === 'done') {
                evtSource.close();
                setProgress(100, 100, 'Finalising output...');
                setTimeout(() => {
                    hideAllLoaders();
                    renderResult(data.result);
                }, 600);
            }

            if (data.status === 'error') {
                evtSource.close();
                hideAllLoaders();
                uploadDropzone.classList.remove('hidden');
                showError(data.error || 'Inference failed');
            }
        };

        evtSource.onerror = () => {
            evtSource.close();
            hideAllLoaders();
            uploadDropzone.classList.remove('hidden');
            showError('Lost connection to server during processing.');
        };
    }

    // ── Progress bar helper ────────────────────────────────────────────────
    function setProgress(value, max, subText) {
        const pct = Math.min(100, Math.round((value / max) * 100));
        progressBarFill.style.width = pct + '%';
        progressPercent.textContent = pct + '%';
        if (subText) progressSub.textContent = subText;
        if (pct >= 100) {
            progressLabel.textContent = 'Wrapping up...';
        } else {
            progressLabel.textContent = 'Analyzing footage...';
        }
    }

    function hideAllLoaders() {
        loadingSection.classList.add('hidden');
        progressSection.classList.add('hidden');
    }

    // ── Render result ──────────────────────────────────────────────────────
    function renderResult(data) {
        mediaContainer.innerHTML = '';

        if (data.type === 'video') {
            const video = document.createElement('video');
            video.className   = 'result-media';
            video.controls    = true;
            video.autoplay    = true;
            video.loop        = true;
            video.muted       = true;
            video.playsInline = true;
            const source = document.createElement('source');
            source.src  = data.url + '?t=' + Date.now();
            source.type = 'video/mp4';
            video.appendChild(source);
            mediaContainer.appendChild(video);
            video.load();
        } else {
            const img = document.createElement('img');
            img.src       = data.url;
            img.className = 'result-media';
            img.alt       = 'Analyzed result';
            mediaContainer.appendChild(img);
        }

        downloadCsvBtn.href = data.csv_url;
        resultSection.classList.remove('hidden');
        uploadDropzone.classList.remove('hidden');
    }

    // ── Error toast ────────────────────────────────────────────────────────
    function showError(message) {
        const errorDiv = document.createElement('div');
        errorDiv.style.cssText = `
            position:fixed; bottom:20px; right:20px;
            background:rgba(239,68,68,0.9); color:#fff;
            padding:1rem 1.5rem; border-radius:12px;
            box-shadow:0 10px 25px rgba(239,68,68,0.3);
            backdrop-filter:blur(10px); z-index:1000;
            transition:opacity 0.5s ease;
        `;
        errorDiv.textContent = message;
        document.body.appendChild(errorDiv);
        setTimeout(() => {
            errorDiv.style.opacity = '0';
            setTimeout(() => errorDiv.remove(), 500);
        }, 5000);
    }
});
