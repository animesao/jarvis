"""Curated offline knowledge base.

A small, hand-verified fact set for short factual questions, so the
assistant can answer without the internet. Entries are matched by
distinctive keyword phrases (longest match wins). This is deliberately
not a general encyclopedia: anything not covered here returns ``None``
and the caller decides whether to try the web (online) or fail closed.
"""
from __future__ import annotations

import re


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower().replace("ё", "е"))).strip()


# (keywords, answer_ru, answer_en) — keywords are matched as substrings of
# the normalized question; the longest matching keyword wins.
_FACTS: list[tuple[tuple[str, ...], str, str]] = [
    # Capitals
    (("столица франции", "capital of france", "франция столица"), "Столица Франции — Париж.", "The capital of France is Paris."),
    (("столица германии", "capital of germany"), "Столица Германии — Берлин.", "The capital of Germany is Berlin."),
    (("столица италии", "capital of italy"), "Столица Италии — Рим.", "The capital of Italy is Rome."),
    (("столица испании", "capital of spain"), "Столица Испании — Мадрид.", "The capital of Spain is Madrid."),
    (("столица великобритании", "capital of the united kingdom", "capital of britain", "столица британии"), "Столица Великобритании — Лондон.", "The capital of the United Kingdom is London."),
    (("столица сша", "capital of the usa", "capital of america", "столица америки"), "Столица США — Вашингтон.", "The capital of the USA is Washington, D.C."),
    (("столица японии", "capital of japan"), "Столица Японии — Токио.", "The capital of Japan is Tokyo."),
    (("столица китая", "capital of china"), "Столица Китая — Пекин.", "The capital of China is Beijing."),
    (("столица россии", "capital of russia"), "Столица России — Москва.", "The capital of Russia is Moscow."),
    (("столица украины", "capital of ukraine"), "Столица Украины — Киев.", "The capital of Ukraine is Kyiv."),
    (("столица казахстана", "capital of kazakhstan"), "Столица Казахстана — Астана.", "The capital of Kazakhstan is Astana."),
    (("столица турции", "capital of turkey"), "Столица Турции — Анкара.", "The capital of Turkey is Ankara."),
    (("столица бразилии", "capital of brazil"), "Столица Бразилии — Бразилиа.", "The capital of Brazil is Brasilia."),
    (("столица канады", "capital of canada"), "Столица Канады — Оттава.", "The capital of Canada is Ottawa."),
    (("столица австралии", "capital of australia"), "Столица Австралии — Канберра.", "The capital of Australia is Canberra."),
    (("столица мексики", "capital of mexico"), "Столица Мексики — Мехико.", "The capital of Mexico is Mexico City."),
    (("столица египта", "capital of egypt"), "Столица Египта — Каир.", "The capital of Egypt is Cairo."),
    (("столица индии", "capital of india"), "Столица Индии — Нью-Дели.", "The capital of India is New Delhi."),
    (("столица кореи", "capital of korea", "столица южной кореи"), "Столица Южной Кореи — Сеул.", "The capital of South Korea is Seoul."),
    (("столица польши", "capital of poland"), "Столица Польши — Варшава.", "The capital of Poland is Warsaw."),
    # Science / nature
    (("скорость света", "speed of light"), "Скорость света в вакууме — 299 792 километра в секунду.", "The speed of light in a vacuum is 299,792 kilometers per second."),
    (("ускорение свободного падения", "acceleration due to gravity"), "Ускорение свободного падения у поверхности Земли — около 9,8 м/с².", "The acceleration due to gravity at Earth's surface is about 9.8 m/s²."),
    (("формула воды", "chemical formula of water", "из чего состоит вода"), "Вода — H₂O: два атома водорода и один атом кислорода.", "Water is H₂O: two hydrogen atoms and one oxygen atom."),
    (("кипит вода", "кипение воды", "boiling point of water"), "Вода кипит при 100 °C на уровне моря.", "Water boils at 100 °C at sea level."),
    (("замерзает вода", "freezing point of water"), "Вода замерзает при 0 °C на уровне моря.", "Water freezes at 0 °C at sea level."),
    (("сколько планет", "how many planets"), "В Солнечной системе восемь планет.", "There are eight planets in the Solar System."),
    (("самая большая планета", "largest planet"), "Самая большая планета Солнечной системы — Юпитер.", "The largest planet in the Solar System is Jupiter."),
    (("самая маленькая планета", "smallest planet"), "Самая маленькая планета Солнечной системы — Меркурий.", "The smallest planet in the Solar System is Mercury."),
    (("ближайшая звезда", "nearest star"), "Ближайшая к нам звезда — Солнце.", "The nearest star to us is the Sun."),
    (("что такое фотосинтез", "what is photosynthesis"), "Фотосинтез — процесс, в котором растения превращают свет, воду и углекислый газ в глюкозу и кислород.", "Photosynthesis is the process by which plants turn light, water and carbon dioxide into glucose and oxygen."),
    (("почему небо голубое", "why is the sky blue"), "Небо кажется голубым, потому что молекулы воздуха рассеивают синий свет сильнее всего — это рэлеевское рассеяние.", "The sky looks blue because air molecules scatter blue light the most — Rayleigh scattering."),
    (("скорость звука", "speed of sound"), "Скорость звука в воздухе около 343 метров в секунду.", "The speed of sound in air is about 343 meters per second."),
    (("сколько хромосом", "how many chromosomes"), "У человека 46 хромосом.", "Humans have 46 chromosomes."),
    (("сколько костей", "how many bones"), "У взрослого человека около 206 костей.", "An adult human has about 206 bones."),
    (("сколько зубов", "how many teeth"), "У взрослого человека обычно 32 зуба.", "Adults usually have 32 teeth."),
    # Geography
    (("самый большой океан", "largest ocean"), "Самый большой океан — Тихий океан.", "The largest ocean is the Pacific Ocean."),
    (("самая длинная река", "longest river"), "Самая длинная река мира — Нил, около 6 650 километров.", "The longest river in the world is the Nile, about 6,650 kilometers."),
    (("самая высокая гора", "tallest mountain", "highest mountain"), "Самая высокая гора — Эверест, 8 848 метров.", "The tallest mountain is Everest, 8,848 meters."),
    (("самая глубокая впадина", "deepest ocean trench"), "Самая глубокая впадина — Марианская, около 11 034 метров.", "The deepest trench is the Mariana Trench, about 11,034 meters deep."),
    (("самая большая страна", "largest country"), "Самая большая страна по площади — Россия.", "The largest country by area is Russia."),
    (("самая маленькая страна", "smallest country"), "Самая маленькая страна — Ватикан.", "The smallest country is Vatican City."),
    (("самая большая пустыня", "largest desert"), "Самая большая горячая пустыня — Сахара.", "The largest hot desert is the Sahara."),
    # History / technology
    (("первый человек в космосе", "first person in space", "первый в космосе"), "Первым человеком в космосе был Юрий Гагарин в 1961 году.", "The first person in space was Yuri Gagarin in 1961."),
    (("когда закончилась вторая мировая", "when did world war ii end", "конец второй мировой"), "Вторая мировая война закончилась в 1945 году.", "World War II ended in 1945."),
    (("кто изобрёл интернет", "who invented the internet", "изобретатель интернета"), "Интернет и Всемирную паутину разработал Тим Бернерс-Ли в 1989 году.", "Tim Berners-Lee developed the internet and the World Wide Web in 1989."),
    (("кто создал python", "who created python", "создатель питона"), "Python создал Гвидо ван Россум в 1991 году.", "Python was created by Guido van Rossum in 1991."),
    (("когда был создан python", "when was python created"), "Python был создан в 1991 году.", "Python was created in 1991."),
    (("когда появилась apple", "when was apple founded"), "Apple была основана в 1976 году Стивом Джобсом, Роном Уэйном и Стивом Возняком.", "Apple was founded in 1976 by Steve Jobs, Ron Wayne and Steve Wozniak."),
    (("когда вышел первый iphone", "when was the first iphone released"), "Первый iPhone вышел в 2007 году.", "The first iPhone was released in 2007."),
    (("кто написал войну и мир", "who wrote war and peace"), "«Войну и мир» написал Лев Толстой.", "War and Peace was written by Leo Tolstoy."),
    (("кто написал гамлет", "who wrote hamlet"), "«Гамлет» написал Уильям Шекспир.", "Hamlet was written by William Shakespeare."),
    (("кто такой эйнштейн", "who is einstein"), "Альберт Эйнштейн — физик, автор теории относительности.", "Albert Einstein was a physicist, author of the theory of relativity."),
    (("кто такой ньютон", "who is newton"), "Исаак Ньютон — физик и математик, автор законов движения и всемирного тяготения.", "Isaac Newton was a physicist and mathematician, author of the laws of motion and universal gravitation."),
    # Math / time
    (("число пи", "what is pi"), "Число π (пи) — около 3,14159.", "Pi (π) is about 3.14159."),
    (("число е", "what is e", "число напер"), "Число e — около 2,71828.", "The constant e is about 2.71828."),
    (("сколько дней в году", "how many days in a year"), "В обычном году 365 дней, в високосном — 366.", "A regular year has 365 days; a leap year has 366."),
    (("сколько часов в сутках", "how many hours in a day"), "В сутках 24 часа.", "There are 24 hours in a day."),
    (("сколько минут в часе", "how many minutes in an hour"), "В часе 60 минут.", "There are 60 minutes in an hour."),
    (("сколько секунд в часе", "how many seconds in an hour"), "В часе 3 600 секунд.", "There are 3,600 seconds in an hour."),
    (("сколько дней в неделе", "how many days in a week"), "В неделе 7 дней.", "There are 7 days in a week."),
    (("сколько месяцев в году", "how many months in a year"), "В году 12 месяцев.", "There are 12 months in a year."),
    (("сколько букв в русском алфавите", "how many letters in the russian alphabet"), "В русском алфавите 33 буквы.", "The Russian alphabet has 33 letters."),
    (("сколько букв в английском алфавите", "how many letters in the english alphabet"), "В английском алфавите 26 букв.", "The English alphabet has 26 letters."),
    # Programming
    (("что такое api", "what is an api"), "API — программный интерфейс: набор правил, по которым программы общаются друг с другом.", "An API is a set of rules that let programs communicate with each other."),
    (("что такое git", "what is git"), "Git — распределённая система контроля версий для кода.", "Git is a distributed version control system for code."),
    (("что такое python", "what is python"), "Python — популярный язык программирования, известный простотой и огромной экосистемой библиотек.", "Python is a popular programming language known for its simplicity and large library ecosystem."),
    (("что такое алгоритм", "what is an algorithm"), "Алгоритм — точная последовательность шагов для решения задачи.", "An algorithm is a precise sequence of steps to solve a task."),
    (("что такое байт", "what is a byte"), "Байт — 8 бит; единица измерения информации.", "A byte is 8 bits, a unit of information."),
    (("что такое бит", "what is a bit"), "Бит — наименьшая единица информации: 0 или 1.", "A bit is the smallest unit of information: 0 or 1."),
    (("что такое сервер", "what is a server"), "Сервер — компьютер или программа, которая отвечает на запросы клиентов по сети.", "A server is a computer or program that answers client requests over a network."),
    (("что такое браузер", "what is a browser"), "Браузер — программа для просмотра веб-страниц, например Chrome или Firefox.", "A browser is a program for viewing web pages, such as Chrome or Firefox."),
    (("что такое операционная система", "what is an operating system"), "Операционная система управляет компьютером и запускает программы — например, Windows, Linux или macOS.", "An operating system manages the computer and runs programs — for example Windows, Linux or macOS."),
    (("что такое компилятор", "what is a compiler"), "Компилятор переводит код с понятного человеку языка программирования в машинный код.", "A compiler translates code written in a programming language into machine code."),
    # Nature / body
    (("что такое луна", "what is the moon"), "Луна — естественный спутник Земли, самый яркий объект ночного неба после Солнца.", "The Moon is Earth's natural satellite, the brightest night-sky object after the Sun."),
    (("что такое комета", "what is a comet"), "Комета — небольшое тело из льда и пыли, которое светится при приближении к Солнцу.", "A comet is a small body of ice and dust that brightens as it approaches the Sun."),
    (("что такое вулкан", "what is a volcano"), "Вулкан — отверстие в земной коре, через которое извергаются лава, пепел и газы.", "A volcano is an opening in the Earth's crust through which lava, ash and gases erupt."),
    (("что такое землетрясение", "what is an earthquake"), "Землетрясение — подземные толчки из-за движения тектонических плит.", "An earthquake is ground shaking caused by movement of tectonic plates."),
    (("что такое сердце", "what is the heart"), "Сердце — мышца, перекачивающая кровь по организму.", "The heart is a muscle that pumps blood around the body."),
    # More science / history / technology (hand-verified, stable facts)
    (("первая женщина в космосе", "first woman in space"), "Первой женщиной в космосе была Валентина Терешкова в 1963 году.", "The first woman in space was Valentina Tereshkova in 1963."),
    (("первый президент сша", "first president of the usa"), "Первый президент США — Джордж Вашингтон.", "The first president of the USA was George Washington."),
    (("самый большой млекопитающий", "largest mammal"), "Самое большое млекопитающее — синий кит.", "The largest mammal is the blue whale."),
    (("самое глубокое озеро", "deepest lake"), "Самое глубокое озеро — Байкал, около 1 642 метров.", "The deepest lake is Baikal, about 1,642 meters deep."),
    (("что такое чёрная дыра", "what is a black hole"), "Чёрная дыра — область пространства, из которой свет не может выйти из-за сильной гравитации.", "A black hole is a region of space where gravity is so strong that light cannot escape."),
    (("что такое вирус", "what is a virus"), "Вирус — инфекционный агент, который размножается только внутри живых клеток.", "A virus is an infectious agent that replicates only inside living cells."),
    (("что такое http", "what is http"), "HTTP — протокол передачи гипертекста, которым браузеры общаются с веб-серверами.", "HTTP is the hypertext transfer protocol browsers use to talk to web servers."),
    (("что такое dns", "what is dns"), "DNS — система, которая переводит имена сайтов (example.com) в IP-адреса.", "DNS is the system that translates site names (example.com) into IP addresses."),
    (("что такое ram", "what is ram"), "RAM — оперативная память: быстрое хранилище данных, которые нужны программам прямо сейчас.", "RAM is random-access memory: fast storage for data programs need right now."),
    (("что такое ssd", "what is an ssd"), "SSD — твердотельный накопитель: хранилище данных на микросхемах, без движущихся частей.", "An SSD is a solid-state drive: storage on chips, with no moving parts."),
    (("что такое open source", "what is open source"), "Open source — программное обеспечение с открытым исходным кодом, которое можно изучать и изменять.", "Open source is software with publicly available source code that anyone can study and modify."),
    (("что такое магнит", "what is a magnet"), "Магнит — тело, создающее магнитное поле и притягивающее железо и его сплавы.", "A magnet is a body that creates a magnetic field and attracts iron and its alloys."),
    (("сколько длится беременность", "how long is pregnancy"), "Беременность человека длится около 40 недель (9 месяцев).", "Human pregnancy lasts about 40 weeks (9 months)."),
    (("самая быстрая птица", "fastest bird"), "Самая быстрая птица — сапсан, в пикировании до 389 километров в час.", "The fastest bird is the peregrine falcon, reaching up to 389 km/h in a dive."),
    (("что такое золото", "what is gold"), "Золото — химический элемент с символом Au и атомным номером 79.", "Gold is a chemical element with the symbol Au and atomic number 79."),
    (("самая высокая гора в европе", "highest mountain in europe"), "Самая высокая гора Европы — Эльбрус, 5 642 метра.", "The highest mountain in Europe is Elbrus, 5,642 meters."),
    (("сколько времени свет до луны", "how long does light take to reach the moon"), "Свет достигает Луны примерно за 1,3 секунды.", "Light takes about 1.3 seconds to reach the Moon."),
    (("что такое планета", "what is a planet"), "Планета — небесное тело, которое вращается вокруг звезды и очищает свою орбиту от других тел.", "A planet is a body orbiting a star that has cleared its orbit of other bodies."),
    (("кто такой шекспир", "who is shakespeare"), "Уильям Шекспир — английский поэт и драматург, автор «Гамлета» и «Ромео и Джульетты».", "William Shakespeare was an English poet and playwright, author of Hamlet and Romeo and Juliet."),
    (("что такое тёмная материя", "what is dark matter"), "Тёмная материя — невидимая материя, чьё гравитационное влияние наблюдают по вращению галактик.", "Dark matter is invisible matter whose gravitational effect is seen in how galaxies rotate."),
    (("сколько планет вокруг солнца", "how many planets orbit the sun"), "Вокруг Солнца вращается восемь планет.", "Eight planets orbit the Sun."),
    (("самая далёкая планета", "farthest planet"), "Самая далёкая от Солнца планета — Нептун.", "The farthest planet from the Sun is Neptune."),
    (("что такое атом", "what is an atom"), "Атом — мельчайшая частица вещества, состоящая из ядра и электронов.", "An atom is the smallest particle of matter, made of a nucleus and electrons."),
    (("что такое днк", "what is dna"), "ДНК — молекула, в которой хранится генетическая информация организма.", "DNA is the molecule that stores an organism's genetic information."),
    # Programming: core concepts
    (("что такое переменная", "what is a variable"), "Переменная — именованное хранилище значения, например x = 42.", "A variable is a named storage for a value, for example x = 42."),
    (("что такое функция", "what is a function"), "Функция — именованный блок кода, который можно вызвать повторно с аргументами.", "A function is a named block of code that can be called again with arguments."),
    (("что такое цикл", "what is a loop"), "Цикл — конструкция, которая повторяет блок кода, пока выполняется условие.", "A loop is a construct that repeats a block of code while a condition holds."),
    (("что такое массив", "what is an array"), "Массив — упорядоченная коллекция значений одного типа, доступ к элементам — по индексу.", "An array is an ordered collection of values of one type, accessed by index."),
    (("что такое строка", "what is a string"), "Строка — последовательность символов, например 'привет'.", "A string is a sequence of characters, for example 'hello'."),
    (("что такое ошибка в программировании", "what is a bug"), "Ошибка (баг) — дефект программы, из-за которого она работает не так, как задумано.", "A bug is a defect that makes a program behave differently from what was intended."),
    (("что такое отладка", "what is debugging"), "Отладка — поиск и исправление ошибок в программе.", "Debugging is finding and fixing errors in a program."),
    (("что такое рекурсия", "what is recursion"), "Рекурсия — функция, которая вызывает сама себя для решения частей задачи.", "Recursion is a function that calls itself to solve sub-problems."),
    (("что такое нейросеть", "what is a neural network"), "Нейросеть — модель машинного обучения, построенная из слоёв связанных вычислительных узлов.", "A neural network is a machine-learning model built from layers of connected computing units."),
    (("что такое машинное обучение", "what is machine learning"), "Машинное обучение — подход, при котором программа находит закономерности в данных вместо явных правил.", "Machine learning is an approach where a program finds patterns in data instead of following explicit rules."),
    (("что такое библиотека", "what is a library"), "Библиотека — готовый набор кода, который программы могут подключать и использовать.", "A library is a ready-made set of code that programs can include and use."),
    (("что такое фреймворк", "what is a framework"), "Фреймворк — основа для приложений: готовые компоненты и правила, внутри которых пишется код.", "A framework is an application foundation: ready components and rules the code is written inside."),
    (("что такое база данных", "what is a database"), "База данных — система для хранения и поиска структурированных данных.", "A database is a system for storing and retrieving structured data."),
    (("что такое sql", "what is sql"), "SQL — язык запросов к реляционным базам данных: выбор, вставка и обновление записей.", "SQL is a query language for relational databases: selecting, inserting and updating records."),
    (("что такое markdown", "what is markdown"), "Markdown — простой текстовый формат разметки: заголовки, списки и ссылки специальными символами.", "Markdown is a simple text markup format using special characters for headings, lists and links."),
    (("что такое utf 8", "what is utf-8"), "UTF-8 — наиболее распространённая кодировка текста: в ней хранится почти весь интернет.", "UTF-8 is the most common text encoding, used by almost all of the internet."),
    (("что такое регулярное выражение", "what is a regular expression"), "Регулярное выражение — шаблон для поиска и замены текста по образцу, например [0-9]+ для чисел.", "A regular expression is a pattern for finding and replacing text, for example [0-9]+ for numbers."),
    (("что такое кэш", "what is a cache"), "Кэш — быстрое временное хранилище уже вычисленных или загруженных данных, чтобы не делать работу заново.", "A cache is a fast temporary store of already computed or loaded data, so work is not redone."),
    (("что такое процесс", "what is a process"), "Процесс — запущенная программа со своей памятью и ресурсами.", "A process is a running program with its own memory and resources."),
    (("что такое поток", "what is a thread"), "Поток — лёгкая единица выполнения внутри процесса; потоки одного процесса делят память.", "A thread is a lightweight unit of execution inside a process; threads of one process share memory."),
    (("что такое ip адрес", "what is an ip address"), "IP-адрес — числовой адрес устройства в сети, например 192.168.1.1.", "An IP address is a numeric network address of a device, for example 192.168.1.1."),
    (("что такое печенька", "что такое cookie", "what is a cookie"), "Cookie — небольшой фрагмент данных, который сайт сохраняет в браузере, например для входа.", "A cookie is a small piece of data a site stores in the browser, for example to keep you signed in."),
    # Programming: tools and workflows
    (("что такое юнит тест", "what is a unit test"), "Юнит-тест проверяет одну маленькую часть программы (функцию или класс) изолированно от остальных.", "A unit test checks one small part of a program (a function or class) in isolation from the rest."),
    (("что такое unittest", "what is unittest"), "unittest — встроенный в Python фреймворк для юнит-тестов: тест-кейсы, assertEqual и запуск через python -m unittest.", "unittest is Python's built-in unit-test framework: test cases, assertEqual and running via python -m unittest."),
    (("что такое pytest", "what is pytest"), "pytest — популярный фреймворк для тестов в Python: короткие тесты-функции и запуск одной командой pytest.", "pytest is a popular Python test framework with short test functions and a single pytest command."),
    (("что такое виртуальное окружение", "what is a virtual environment"), "Виртуальное окружение — изолированная папка с собственным Python и пакетами для одного проекта.", "A virtual environment is an isolated folder with its own Python and packages for one project."),
    (("что такое pip", "what is pip"), "pip — менеджер пакетов Python: устанавливает библиотеки командой pip install.", "pip is Python's package manager: it installs libraries with pip install."),
    (("что такое requirements txt", "what is requirements.txt"), "requirements.txt — список зависимостей проекта с версиями; устанавливается командой pip install -r requirements.txt.", "requirements.txt is a project's dependency list with versions, installed with pip install -r requirements.txt."),
    (("что такое репозиторий", "what is a repository"), "Репозиторий — хранилище проекта с его историей изменений, например на GitHub.", "A repository is a project store with its change history, for example on GitHub."),
    (("что такое коммит", "what is a commit"), "Коммит — сохранённое изменение в репозитории: снимок кода с описанием, что и зачем сделано.", "A commit is a saved change in a repository: a snapshot of the code with a message saying what and why."),
    (("что такое ветка", "what is a git branch"), "Ветка — параллельная линия разработки в Git, чтобы не мешать основной версии.", "A branch is a parallel line of development in Git, so work does not disturb the main version."),
    (("что такое pull request", "что такое пулл реквест"), "Pull request — предложение объединить изменения из ветки в основную, с проверкой и обсуждением.", "A pull request is a proposal to merge changes from a branch into the main one, with review and discussion."),
    (("что такое docker", "what is docker"), "Docker упаковывает программу и её окружение в контейнер, который запускается одинаково на любой машине.", "Docker packages a program and its environment into a container that runs the same on any machine."),
    (("что такое rest api", "what is a rest api"), "REST API — веб-интерфейс на HTTP: клиент отправляет запросы GET/POST/PUT/DELETE, сервер отвечает, часто JSON-ом.", "A REST API is an HTTP web interface: the client sends GET/POST/PUT/DELETE requests and the server answers, often with JSON."),
    (("что такое json", "what is json"), "JSON — текстовый формат обмена данными: пары ключ-значение и массивы, например {\"name\": \"Jarvis\"}.", "JSON is a text data-exchange format: key-value pairs and arrays, for example {\"name\": \"Jarvis\"}."),
    (("что такое pep8", "what is pep8"), "PEP 8 — руководство по стилю кода на Python: отступы в 4 пробела, длина строки, именование.", "PEP 8 is Python's code-style guide: 4-space indents, line length and naming."),
    # Programming: common errors
    (("что такое nameerror", "what is nameerror"), "NameError — имя переменной или функции не определено: опечатка или использование до объявления.", "NameError means a name is not defined: a typo or using it before declaration."),
    (("что такое typeerror", "what is typeerror"), "TypeError — операция применена к неподходящему типу: например, сложение строки и числа.", "TypeError means an operation was applied to the wrong type, for example adding a string and a number."),
    (("что такое importerror", "what is importerror", "что такое modulenotfounderror"), "ImportError/ModuleNotFoundError — модуль не найден: пакет не установлен или имя указано неверно.", "ImportError/ModuleNotFoundError means the module was not found: the package is not installed or the name is wrong."),
    (("что такое синтаксическая ошибка", "what is a syntax error"), "Синтаксическая ошибка — код не соответствует правилам языка: пропущена скобка, двоеточие или отступ.", "A syntax error means the code breaks the language rules: a missing bracket, colon or indent."),
    (("что такое значение ошибки", "что такое exception", "what is an exception"), "Исключение (exception) — сигнал программы об ошибке во время работы; его можно перехватить блоком try/except.", "An exception is a program's error signal at runtime; it can be caught with a try/except block."),
]


def answer_from_knowledge(text: str, lang: str = "ru") -> str | None:
    """Return a curated fact answer, or ``None`` if nothing matches."""
    if not isinstance(text, str) or not text.strip():
        return None
    normalized = _normalize(text)
    best: tuple[int, str] | None = None
    for keywords, answer_ru, answer_en in _FACTS:
        for keyword in keywords:
            if _normalize(keyword) in normalized:
                if best is None or len(keyword) > best[0]:
                    best = (len(keyword), answer_ru if lang == "ru" else answer_en)
    return best[1] if best else None


def fact_count() -> int:
    return len(_FACTS)
