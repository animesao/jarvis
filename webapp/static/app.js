const wrap = document.getElementById('wrap');
const inp = document.getElementById('inp');
const send = document.getElementById('send');
const chat = document.getElementById('chat');
const statusEl = document.getElementById('status');
const statusText = document.getElementById('status-text');
const copy = {
  ru: {
    brandCaption: 'ПЕРСОНАЛЬНЫЙ ИИ-АССИСТЕНТ', localChannel: 'ЛОКАЛЬНЫЙ КАНАЛ',
    statusReady: 'СИСТЕМА ГОТОВА', statusLoading: 'ПОДКЛЮЧЕНИЕ…', statusUnavailable: 'СИСТЕМА НЕ ГОТОВА',
    systemLabel: 'СИСТЕМА', systemStateLabel: 'СОСТОЯНИЕ СИСТЕМЫ', checking: 'Проверяю подключение…',
    backendLabel: 'Бэкенд', modelLabel: 'Модель', healthWaiting: 'Получаю статус выбранной системы.',
    skillsLabel: 'БЫСТРЫЕ НАВЫКИ', skillTime: 'Текущее время', skillTimeHint: 'Локальный навык',
    skillDate: 'Дата и день недели', skillDateHint: 'Локальный навык', skillWeather: 'Погода',
    skillWeatherHint: 'Запрос к интернету', skillSearch: 'Поиск в сети', skillSearchHint: 'Введите запрос',
    skillRead: 'Прочитать страницу', skillReadHint: 'Вставьте HTTPS-ссылку', privacyTitle: 'Под вашим контролем',
    privacyNote: 'Свободные вопросы обрабатывает локальное ядро neural_runtime. Поиск, чтение страниц и погода используют интернет.',
    eyebrow: 'ПЕРСОНАЛЬНЫЙ ИНТЕЛЛЕКТУАЛЬНЫЙ ИНТЕРФЕЙС', greetingTitle: 'Слушаю вас, сэр.',
    greetingSub: 'Введите команду или выберите навык из панели.', localTime: 'ЛОКАЛЬНОЕ ВРЕМЯ',
    channelLabel: 'ТЕКСТОВЫЙ КАНАЛ · 01', conversationTitle: 'Диалог с J.A.R.V.I.S.', sessionLocal: 'СЕАНС АКТИВЕН',
    send: 'ОТПРАВИТЬ', composeHint: 'ENTER — отправить · Выберите быстрый навык или введите сообщение',
    networkHint: 'ПОИСК И ПОГОДА ИСПОЛЬЗУЮТ ИНТЕРНЕТ', voiceToggle: 'Голосовые ответы',
    placeholder: 'Обратитесь к Джарвису…',
    assistant: 'J.A.R.V.I.S.', you: 'ВЫ', welcome: 'Слушаю вас, сэр. Чем могу помочь?',
    readyDetail: 'Локальное ядро прошло все проверки готовности генерации текста.',
    loadingDetail: 'Локальное ядро запускается. Статус обновится автоматически.',
    unavailableDetail: 'Собственное ядро ещё не готово: проверьте библиотеку, локальную модель и tokenizer. Быстрые навыки остаются доступны.',
    timePrompt: 'Который час?', datePrompt: 'Какая сегодня дата?', weatherPrompt: 'Какая погода?',
    searchPrompt: 'Поищи в интернете ', readPrompt: 'Прочитай страницу https://'
  },
  en: {
    brandCaption: 'PERSONAL AI ASSISTANT', localChannel: 'LOCAL CHANNEL',
    statusReady: 'SYSTEM READY', statusLoading: 'CONNECTING…', statusUnavailable: 'SYSTEM NOT READY',
    systemLabel: 'SYSTEM', systemStateLabel: 'SYSTEM STATUS', checking: 'Checking connection…',
    backendLabel: 'Backend', modelLabel: 'Model', healthWaiting: 'Reading selected system status.',
    skillsLabel: 'QUICK SKILLS', skillTime: 'Current time', skillTimeHint: 'Local skill',
    skillDate: 'Date and weekday', skillDateHint: 'Local skill', skillWeather: 'Weather',
    skillWeatherHint: 'Uses the internet', skillSearch: 'Web search', skillSearchHint: 'Enter a query',
    skillRead: 'Read a web page', skillReadHint: 'Paste an HTTPS link', privacyTitle: 'Under your control',
    privacyNote: 'Free-form chat uses the local neural_runtime core. Search, page reading, and weather use the internet.',
    eyebrow: 'PERSONAL INTELLIGENCE INTERFACE', greetingTitle: 'At your service, sir.',
    greetingSub: 'Enter a command or choose a skill from the panel.', localTime: 'LOCAL TIME',
    channelLabel: 'TEXT CHANNEL · 01', conversationTitle: 'Conversation with J.A.R.V.I.S.', sessionLocal: 'SESSION ACTIVE',
    send: 'SEND', composeHint: 'ENTER — send · Choose a quick skill or type a message',
    networkHint: 'SEARCH AND WEATHER USE THE INTERNET', voiceToggle: 'Voice replies',
    placeholder: 'Address J.A.R.V.I.S.…',
    assistant: 'J.A.R.V.I.S.', you: 'YOU', welcome: 'I am listening, sir. How can I help?',
    readyDetail: 'The local core passed all text-generation readiness checks.',
    loadingDetail: 'The local core is starting. Status will update automatically.',
    unavailableDetail: 'The owned core is not ready. Check the native library and local model/tokenizer; quick skills remain available.',
    timePrompt: 'What time is it?', datePrompt: "What's the date?", weatherPrompt: 'Weather',
    searchPrompt: 'Search the web for ', readPrompt: 'Read page https://'
  }
};
let language = 'ru';
let busy = false;
let latestHealth = null;
const messages = [];
const conversationId = window.crypto?.randomUUID?.() ||
  ('web-' + Date.now().toString(36) + '-' + Math.random().toString(36).slice(2));

function addMsg(role, text) {
  const div = document.createElement('div');
  div.className = 'msg ' + (role === 'user' ? 'user' : 'bot');
  const who = document.createElement('div');
  who.className = 'who';
  who.textContent = role === 'user' ? copy[language].you : copy[language].assistant;
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.textContent = text;
  div.append(who, bubble);
  wrap.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
  return div;
}

function addTyping() {
  const div = document.createElement('div');
  div.className = 'msg bot typing';
  const who = document.createElement('div');
  who.className = 'who';
  who.textContent = copy[language].assistant;
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  for (let index = 0; index < 3; index += 1) {
    const dot = document.createElement('span');
    dot.className = 'typing-dot';
    dot.setAttribute('aria-hidden', 'true');
    bubble.appendChild(dot);
  }
  div.append(who, bubble);
  wrap.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
  return div;
}

function applyLanguage(nextLanguage) {
  language = nextLanguage;
  const strings = copy[language];
  document.documentElement.lang = language;
  document.querySelectorAll('[data-i18n]').forEach(element => {
    const value = strings[element.dataset.i18n];
    if (value) element.textContent = value;
  });
  document.getElementById('btn-ru').setAttribute('aria-pressed', String(language === 'ru'));
  document.getElementById('btn-en').setAttribute('aria-pressed', String(language === 'en'));
  document.getElementById('btn-ru').classList.toggle('on', language === 'ru');
  document.getElementById('btn-en').classList.toggle('on', language === 'en');
  inp.placeholder = strings.placeholder;
  inp.setAttribute('aria-label', language === 'ru' ? 'Сообщение для J.A.R.V.I.S.' : 'Message J.A.R.V.I.S.');
  document.querySelector('.language-switch').setAttribute('aria-label', language === 'ru' ? 'Язык интерфейса' : 'Interface language');
  document.querySelector('.sidebar').setAttribute('aria-label', language === 'ru' ? 'Состояние системы и навыки ассистента' : 'System status and assistant skills');
  document.querySelector('.skill-list').setAttribute('aria-label', language === 'ru' ? 'Навыки ассистента' : 'Assistant skills');
  document.querySelector('.system-card').setAttribute('aria-label', language === 'ru' ? 'Состояние бэкенда' : 'Backend status');
  document.querySelector('.conversation-panel').setAttribute('aria-label', language === 'ru' ? 'Разговор с J.A.R.V.I.S.' : 'Conversation with J.A.R.V.I.S.');
  document.querySelector('.clock-card').setAttribute('aria-label', language === 'ru' ? 'Местные дата и время' : 'Local date and time');
  wrap.querySelectorAll('.msg').forEach(message => {
    const label = message.querySelector('.who');
    if (label) label.textContent = message.classList.contains('user') ? strings.you : strings.assistant;
  });
  renderHealth(latestHealth);
  updateClock();
}

function renderHealth(data) {
  const strings = copy[language];
  const stateElement = document.getElementById('system-state');
  const detailElement = document.getElementById('system-detail');
  if (!data) {
    statusEl.className = 'status-pill loading';
    statusText.textContent = strings.statusLoading;
    stateElement.textContent = strings.checking;
    detailElement.textContent = strings.healthWaiting;
    return;
  }
  const status = data.status;
  if (status === 'ready') {
    statusEl.className = 'status-pill';
    statusText.textContent = strings.statusReady;
    stateElement.textContent = strings.statusReady;
    detailElement.textContent = strings.readyDetail;
  } else if (status === 'loading') {
    statusEl.className = 'status-pill loading';
    statusText.textContent = strings.statusLoading;
    stateElement.textContent = strings.loadingDetail;
    detailElement.textContent = strings.loadingDetail;
  } else {
    statusEl.className = 'status-pill error';
    statusText.textContent = strings.statusUnavailable;
    stateElement.textContent = strings.statusUnavailable;
    detailElement.textContent = data.error || strings.unavailableDetail;
  }
  const backend = data.provider || data.backend_identity || data.backend || '—';
  const model = data.model || data.backend_status?.model_identity || '—';
  document.getElementById('backend-name').textContent = String(backend).toUpperCase();
  document.getElementById('model-name').textContent = String(model);
  statusEl.title = data.error || '';
}

function updateClock() {
  const now = new Date();
  const locale = language === 'ru' ? 'ru-RU' : 'en-US';
  document.getElementById('clock').textContent = new Intl.DateTimeFormat(locale, {
    hour: '2-digit', minute: '2-digit'
  }).format(now);
  document.getElementById('clock-date').textContent = new Intl.DateTimeFormat(locale, {
    day: 'numeric', month: 'short'
  }).format(now);
}

// Voice replies use the browser's built-in speechSynthesis (no assets,
// no server round-trip). The "jarvis" flavour: slightly low pitch,
// measured pace, and a British voice when the OS offers one.
function speakReply(text) {
  const toggle = document.getElementById('voice-toggle');
  if (!toggle?.checked || !('speechSynthesis' in window)) return;
  try {
    speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    const voices = speechSynthesis.getVoices();
    const wanted = language === 'en'
      ? /Daniel|George|Ryan|Google UK English|Microsoft Ryan/i
      : /ru[-_]/i;
    utterance.voice = voices.find(v => wanted.test(v.name) || wanted.test(v.lang)) || null;
    utterance.lang = language === 'ru' ? 'ru-RU' : 'en-GB';
    utterance.rate = 0.95;
    utterance.pitch = 0.8;
    speechSynthesis.speak(utterance);
  } catch (_) { /* voice is a bonus; text already rendered */ }
}

async function ask() {
  if (busy) return;
  const text = inp.value.trim();
  if (!text) return;
  busy = true;
  send.disabled = true;
  inp.value = '';
  const userMessage = {role: 'user', content: text};
  const requestMessages = messages.concat([userMessage]);
  addMsg('user', text);
  const typing = addTyping();
  try {
    const response = await fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({messages: requestMessages, language, conversation_id: conversationId})
    });
    const data = await response.json();
    if (!response.ok || typeof data.reply !== 'string') {
      throw new Error(data.error || (language === 'ru' ? 'Запрос не выполнен' : 'Request failed'));
    }
    messages.push(userMessage, {role: 'assistant', content: data.reply});
    typing.remove();
    addMsg('assistant', data.reply);
    speakReply(data.reply);
  } catch (error) {
    typing.remove();
    const fallback = language === 'ru' ? 'Ошибка связи с ассистентом' : 'Could not reach the assistant';
    addMsg('assistant', '⚠ ' + (error.message || fallback));
  } finally {
    busy = false;
    send.disabled = false;
    inp.focus();
  }
}

// Voice input via the browser's built-in SpeechRecognition (Chrome/Edge
// use webkitSpeechRecognition). No weights, no server: the transcript is
// sent through the normal chat path, so answers can be spoken back.
const micBtn = document.getElementById('mic-btn');
const SpeechRecognitionCtor = window.SpeechRecognition || window.webkitSpeechRecognition;
if (!SpeechRecognitionCtor) {
  micBtn.style.display = 'none';
} else {
  const recognition = new SpeechRecognitionCtor();
  recognition.continuous = false;
  recognition.interimResults = false;
  const stopRecording = () => micBtn.classList.remove('recording');
  recognition.onresult = event => {
    const transcript = event.results[0]?.[0]?.transcript?.trim();
    if (transcript) {
      inp.value = transcript;
      ask();
    }
  };
  recognition.onend = stopRecording;
  recognition.onerror = stopRecording;
  micBtn.addEventListener('click', () => {
    if (micBtn.classList.contains('recording')) {
      recognition.stop();
      return;
    }
    recognition.lang = language === 'ru' ? 'ru-RU' : 'en-US';
    try {
      recognition.start();
      micBtn.classList.add('recording');
    } catch (_) { /* already running */ }
  });
}

document.getElementById('chat-form').addEventListener('submit', event => {
  event.preventDefault();
  ask();
});

document.querySelectorAll('[data-skill]').forEach(button => {
  button.addEventListener('click', () => {
    const skill = button.dataset.skill;
    const prompt = copy[language][skill + 'Prompt'];
    if (!prompt) return;
    inp.value = prompt;
    inp.focus();
    inp.setSelectionRange(prompt.length, prompt.length);
    if (button.dataset.send === 'true') ask();
  });
});

document.getElementById('btn-ru').addEventListener('click', () => applyLanguage('ru'));
document.getElementById('btn-en').addEventListener('click', () => applyLanguage('en'));

async function health() {
  try {
    const response = await fetch('/api/health', {cache: 'no-store'});
    const data = await response.json();
    latestHealth = data;
    renderHealth(data);
  } catch (_) {
    latestHealth = {status: 'unavailable', error: ''};
    renderHealth(latestHealth);
    statusText.textContent = language === 'ru' ? 'СЕРВЕР НЕДОСТУПЕН' : 'SERVER OFFLINE';
  }
}

health();
updateClock();
setInterval(health, 5000);
setInterval(updateClock, 30000);

window.addEventListener('pagehide', () => {
  const payload = new Blob([JSON.stringify({conversation_id: conversationId})], {type: 'application/json'});
  if (navigator.sendBeacon) navigator.sendBeacon('/api/conversation/close', payload);
});
