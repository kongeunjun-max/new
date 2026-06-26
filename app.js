// AI Image Analyzer Core Logic

// English-to-Korean Translations for COCO-SSD Detected Objects
const OBJECT_TRANSLATIONS = {
    "person": "사람", "bicycle": "자전거", "car": "자동차", "motorcycle": "오토바이",
    "airplane": "비행기", "bus": "버스", "train": "기차", "truck": "트럭", "boat": "보트",
    "traffic light": "신호등", "fire hydrant": "소화전", "stop sign": "정지 표지판",
    "parking meter": "주차 요금기", "bench": "벤치", "bird": "새", "cat": "고양이",
    "dog": "개", "horse": "말", "sheep": "양", "cow": "소", "elephant": "코끼리",
    "bear": "곰", "neutral": "기타", "zebra": "얼룩말", "giraffe": "기린", "backpack": "배낭",
    "umbrella": "우산", "handbag": "핸드백", "tie": "넥타이", "suitcase": "여행 가방",
    "frisbee": "프리스비", "skis": "스키", "snowboard": "스노보드", "sports ball": "스포츠 공",
    "kite": "연", "baseball bat": "야구 배트", "baseball glove": "야구 글러브",
    "skateboard": "스케이트보드", "surfboard": "서핑보드", "tennis racket": "테니스 라켓",
    "bottle": "병 / 물병", "wine glass": "와인 잔", "cup": "컵", "fork": "포크",
    "knife": "칼 / 식도", "spoon": "숟가락", "bowl": "그릇 / 공기", "banana": "바나나",
    "apple": "사과", "sandwich": "샌드위치", "orange": "오렌지", "broccoli": "브로콜리",
    "carrot": "당근", "hot dog": "핫도그", "pizza": "피자", "donut": "도넛", "cake": "케이크",
    "chair": "의자", "couch": "소파", "potted plant": "화분 식물", "bed": "침대",
    "dining table": "식탁", "toilet": "변기", "tv": "텔레비전", "laptop": "노트북",
    "mouse": "마우스", "remote": "리모컨", "keyboard": "키보드", "cell phone": "휴대폰",
    "microwave": "전자레인지", "oven": "오븐", "toaster": "토스터", "sink": "싱크대",
    "refrigerator": "냉장고", "book": "책", "clock": "시계", "vase": "꽃병",
    "scissors": "가위", "teddy bear": "테디 베어", "hair drier": "헤어 드라이어",
    "toothbrush": "칫솔"
};

// English-to-Korean Translations for common Scene/Place categories (MobileNet classes)
const SCENE_TRANSLATIONS = {
    "seashore": "해변 / 바닷가", "sandbar": "모래사장", "promontory": "곶 / 절벽 해안",
    "valley": "계곡 / 골짜기", "cliff": "절벽 / 벼랑", "volcano": "화산지대", "lakeside": "호숫가",
    "restaurant": "레스토랑 / 식당", "coffee shop": "카페 / 커피숍", "library": "도서관",
    "classroom": "교실", "office": "사무실", "living room": "거실", "bedroom": "침실",
    "kitchen": "주방 / 부엌", "street": "거리 / 도로", "park": "공원 / 공공 정원",
    "mountain": "산악 지대", "forest": "숲 / 산림", "garden": "정원 / 마당",
    "desktop computer": "데스크톱 컴퓨터 컴퓨터 환경", "laptop": "노트북 컴퓨터 환경",
    "notebook": "노트북 / 컴퓨터 작업 공간", "monitor": "컴퓨터 모니터화면", "screen": "화면 디스플레이",
    "stage": "무대 / 공연장", "arena": "경기장 / 아레나", "patio": "테라스 / 안뜰",
    "greenhouse": "온실 / 비닐하우스", "church": "교회 / 종교 사원", "palace": "궁전 / 성",
    "cinema": "영화관 / 극장", "bakery": "빵집 / 베이커리", "bookshop": "서점",
    "supermarket": "대형마트 / 슈퍼마켓", "toyshop": "장난감 가게", "apparel": "옷가게 / 의류 상점",
    "green grocer": "청과물 상점", "barbershop": "이발소 / 미용실", "hospital": "병원",
    "laboratory": "실험실 / 연구실", "museum": "박물관 / 전시관", "gallery": "미술관 / 갤러리",
    "airport": "공항 터미널", "station": "기차역 / 지하철역", "dock": "부두 / 선착장",
    "bridge": "다리 / 교량", "dam": "댐 / 수문", "highway": "고속도로 / 간선도로",
    "balcony": "발코니 / 베란다", "corridor": "복도 / 통로", "skyline": "도시 스카이라인 / 도심",
    "sky": "하늘 / 대기", "sunset": "일몰 / 노을", "sunrise": "일출 / 여명",
    "clouds": "구름 낀 하늘"
};

// Global Model Instances
let mobilenetModel = null;
let cocossdModel = null;

// App State
let loadedImage = null;

// Initialize on Load
window.addEventListener('DOMContentLoaded', async () => {
    // Initialize models concurrently
    await loadModels();
    
    // Set up Drag & Drop listeners
    initDropzone();
});

// Load deep learning models
async function loadModels() {
    try {
        // Load MobileNet
        mobilenetModel = await mobilenet.load();
        updateModelStatus('status-mobilenet', true);
        
        // Load COCO-SSD
        cocossdModel = await cocoSsd.load();
        updateModelStatus('status-cocossd', true);
    } catch (e) {
        console.error("AI Model Loading Error:", e);
        alert("신경망 모델을 불러오는 중 오류가 발생했습니다. 새로고침 후 다시 시도해 주세요.");
    }
}

// Update badges on loading status
function updateModelStatus(elementId, success) {
    const row = document.getElementById(elementId);
    if (!row) return;
    
    const badge = row.querySelector('.badge');
    if (success) {
        badge.className = 'badge ready';
        badge.textContent = '준비 완료';
    } else {
        badge.className = 'badge loading';
        badge.textContent = '로딩 실패';
    }
}

// Set up Dropzone Event Hooks
function initDropzone() {
    const dropzone = document.getElementById('dropzone');
    
    // Prevent browser defaults for files drop
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropzone.addEventListener(eventName, preventDefaults, false);
    });
    
    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }
    
    // Highlight dropzone on dragover
    ['dragenter', 'dragover'].forEach(eventName => {
        dropzone.addEventListener(eventName, () => {
            dropzone.classList.add('dragover');
        }, false);
    });
    
    ['dragleave', 'drop'].forEach(eventName => {
        dropzone.addEventListener(eventName, () => {
            dropzone.classList.remove('dragover');
        }, false);
    });
    
    // Handle dropped files
    dropzone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files && files.length > 0) {
            processImageFile(files[0]);
        }
    }, false);
}

// Click trigger for dropzone
function triggerFileSelect() {
    document.getElementById('file-input').click();
}

// Handle traditional file input selects
function handleFileSelect(e) {
    const files = e.target.files;
    if (files && files.length > 0) {
        processImageFile(files[0]);
    }
}

// Read image and display
function processImageFile(file) {
    if (!file.type.startsWith('image/')) {
        alert('이미지 파일(JPG, PNG, WEBP 등)만 분석이 가능합니다.');
        return;
    }
    
    // Check if models are ready
    if (!mobilenetModel || !cocossdModel) {
        alert('AI 모델이 아직 불러와지지 않았습니다. 잠시만 기다려 주세요.');
        return;
    }
    
    const reader = new FileReader();
    reader.onload = function(event) {
        const img = new Image();
        img.onload = function() {
            loadedImage = img;
            
            // Switch Viewports
            document.getElementById('dropzone').style.display = 'none';
            document.getElementById('visualizer-container').style.display = 'flex';
            document.getElementById('reset-footer').style.display = 'block';
            
            // Start Canvas drawing and Scanner overlays
            analyzeImage();
        };
        img.src = event.target.result;
    };
    reader.readAsDataURL(file);
}

// Draw image to Canvas and run neural nets
async function analyzeImage() {
    const canvas = document.getElementById('analyzer-canvas');
    const ctx = canvas.getContext('2d');
    
    const img = loadedImage;
    
    // Resize canvas based on aspect ratio
    const maxWidth = 800;
    const maxHeight = 500;
    let width = img.width;
    let height = img.height;
    
    if (width > maxWidth) {
        height *= maxWidth / width;
        width = maxWidth;
    }
    if (height > maxHeight) {
        width *= maxHeight / height;
        height = maxHeight;
    }
    
    canvas.width = width;
    canvas.height = height;
    
    // Draw original image
    ctx.drawImage(img, 0, 0, width, height);
    
    // Active laser scanning animation
    const laser = document.getElementById('scanner-laser');
    const overlay = document.getElementById('scanner-text');
    
    laser.classList.add('active');
    overlay.style.display = 'flex';
    
    // Run Predictions Concurrently
    try {
        const [objects, classifications] = await Promise.all([
            cocossdModel.detect(canvas),
            mobilenetModel.classify(canvas)
        ]);
        
        // Stop scanning visuals
        laser.classList.remove('active');
        overlay.style.display = 'none';
        
        // Render findings
        renderAnalysisResults(objects, classifications, ctx, width, height);
        
    } catch (err) {
        console.error("Analysis execution failed", err);
        laser.classList.remove('active');
        overlay.style.display = 'none';
        alert("이미지를 분석하는 도중 신경망 모델 내부 에러가 발생했습니다.");
    }
}

// Render bounding boxes and statistics on sidebar
function renderAnalysisResults(objects, classifications, ctx, canvasWidth, canvasHeight) {
    // 1. Draw Neon Bounding Boxes on Canvas
    objects.forEach(obj => {
        const [x, y, width, height] = obj.bbox;
        const scorePercent = Math.round(obj.score * 100);
        
        // Translate class name
        const kName = OBJECT_TRANSLATIONS[obj.class] || obj.class;
        
        // Neon boundary styling
        ctx.strokeStyle = 'hsl(182, 100%, 48%)'; // Neon Cyan
        ctx.lineWidth = 3;
        ctx.shadowColor = 'hsla(182, 100%, 48%, 0.4)';
        ctx.shadowBlur = 8;
        
        // Draw box with rounded corner effects
        ctx.beginPath();
        ctx.rect(x, y, width, height);
        ctx.stroke();
        
        // Reset shadows for text drawing
        ctx.shadowBlur = 0;
        
        // Tag label overlay
        ctx.fillStyle = 'hsla(182, 100%, 48%, 0.85)';
        ctx.fillRect(x, y - 24, ctx.measureText(`${kName} (${scorePercent}%)`).width + 16, 24);
        
        ctx.fillStyle = '#0b0a0e';
        ctx.font = 'bold 11px Inter, sans-serif';
        ctx.textBaseline = 'middle';
        ctx.fillText(`${kName} (${scorePercent}%)`, x + 8, y - 12);
    });
    
    // 2. Render Scene Classifications Sidebar
    const sceneEmpty = document.getElementById('scene-empty');
    const sceneList = document.getElementById('scene-list');
    
    sceneEmpty.style.display = 'none';
    sceneList.style.display = 'flex';
    sceneList.innerHTML = '';
    
    classifications.forEach(pred => {
        const scorePercent = Math.round(pred.probability * 100);
        
        // Translate scene names if found, otherwise clean label text
        let kName = SCENE_TRANSLATIONS[pred.className.split(',')[0].toLowerCase()] || pred.className.split(',')[0];
        // Capitalize first letters of words
        kName = kName.charAt(0).toUpperCase() + kName.slice(1);
        
        const row = document.createElement('div');
        row.className = 'result-item';
        row.innerHTML = `
            <div class="result-meta">
                <span class="result-label">${kName}</span>
                <span class="result-score">${scorePercent}%</span>
            </div>
            <div class="progress-bar-bg">
                <div class="progress-bar-fill" style="width: ${scorePercent}%;"></div>
            </div>
        `;
        sceneList.appendChild(row);
    });
    
    // 3. Render Detected Objects Sidebar
    const objectsEmpty = document.getElementById('objects-empty');
    const objectsList = document.getElementById('objects-list');
    
    objectsEmpty.style.display = 'none';
    objectsList.style.display = 'flex';
    objectsList.innerHTML = '';
    
    if (objects.length > 0) {
        // Group identical object items (e.g. 3 persons -> Person x3)
        const counts = {};
        objects.forEach(obj => {
            const kName = OBJECT_TRANSLATIONS[obj.class] || obj.class;
            counts[kName] = (counts[kName] || 0) + 1;
        });
        
        const pillContainer = document.createElement('div');
        pillContainer.className = 'object-pill-container';
        
        Object.keys(counts).forEach(label => {
            const pill = document.createElement('div');
            pill.className = 'object-pill';
            pill.innerHTML = `
                <span>${label}</span>
                <span class="object-qty">${counts[label]}</span>
            `;
            pillContainer.appendChild(pill);
        });
        
        objectsList.appendChild(pillContainer);
    } else {
        objectsList.innerHTML = '<div class="empty-state">사진 내에서 뚜렷한 물체를 감지하지 못했습니다.</div>';
    }
}

// Reset Analyzer to upload new photo
function resetAnalyzer() {
    loadedImage = null;
    
    // Clear Canvas
    const canvas = document.getElementById('analyzer-canvas');
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    
    // Reset sidebars
    document.getElementById('scene-list').style.display = 'none';
    document.getElementById('scene-empty').style.display = 'block';
    
    document.getElementById('objects-list').style.display = 'none';
    document.getElementById('objects-empty').style.display = 'block';
    
    // Switch Viewports back
    document.getElementById('visualizer-container').style.display = 'none';
    document.getElementById('dropzone').style.display = 'flex';
    document.getElementById('reset-footer').style.display = 'none';
    
    // Reset file input
    document.getElementById('file-input').value = '';
}
