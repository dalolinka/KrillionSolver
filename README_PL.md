# KrillionSolver

[English](README_ENG.md) · **Polski**

Desktopowy asystent Krillion dla Windows 11. Odczytuje pytanie z widocznego okna Roblox, wyszukuje odpowiedzi lokalnie i opcjonalnie uzupełnia listę przez Groq. Kopiowanie odpowiedzi oraz rejestrowanie wyniku kontroluje gracz.

Aktualny silnik rozróżnia nowe i zapisane propozycje AI, ocenia oczywistość w kontekście pytania i porównuje odpowiedzi z rzeczywistą historią rozgrywek. Uzasadnienie wyboru pojawia się po najechaniu na źródło odpowiedzi. Wyniki porównania 120B/20B, testu 31 pytań oraz ograniczenia rankingu opisuje [raport jakości odpowiedzi](RANKING_REPORT.md).

## Uruchomienie

W systemie Windows 11 z zainstalowanymi Git i Pythonem 3.13 otwórz PowerShell. Jeśli pobierasz projekt po raz pierwszy, wykonaj poniższe polecenia. Jeśli masz już repozytorium, przejdź do jego katalogu.

```powershell
git clone https://github.com/dalolinka/KrillionSolver.git
cd KrillionSolver
```

Utwórz środowisko wirtualne i zainstaluj zależności.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Opcjonalnie aktywuj środowisko poleceniem `.\.venv\Scripts\Activate.ps1`. W systemach macOS i Linux środowisko Pythona aktywuje się poleceniem `source .venv/bin/activate`. Sama aplikacja okienkowa wymaga Windows, ponieważ przechwytuje okno gry przez Win32.

Aby przeszukiwać pełne archiwum odpowiedzi, uruchom importer raz po sklonowaniu projektu. Pobierze on publiczne archiwum i utworzy lokalny plik `krillion.db`. Możesz także przekazać ścieżkę do pobranego pliku `.jsonl.gz`. Bez tego kroku asystent zacznie od przykładów z `answers.json`.

```powershell
.\.venv\Scripts\python.exe .\import_dataset.py
```

Jeśli chcesz korzystać z Groq, utwórz plik `.env` w katalogu projektu i wpisz do niego swój klucz zamiast wartości przykładowej.

```dotenv
GROQ_API_KEY=your_groq_api_key
```

Ranking uczy się z zapisanych wyników i preferuje odpowiedzi, które zdobywały 85–100 punktów. Aby zmienić skłonność modelu do ryzyka lub styl odpowiedzi, dostosuj instrukcje w `answer_strategy.py`. Obsługę okien innych gier można dodać w `game_window.py`, a rozpoznawanie ich paneli w `vision.py`.

Uruchom asystenta z katalogu projektu.

```powershell
.\.venv\Scripts\python.exe .\main.py
```

1. Ustaw okno asystenta obok widocznego panelu gry. Kliknij **Automatic Detection OFF**, aby przełączyć wykrywanie na **ON**, i wróć do gry.
2. Po rozpoznaniu pytania pojawią się najlepsza odpowiedź, jej źródło, alternatywy oraz czasy poszczególnych etapów. **Copy best** kopiuje pierwszą odpowiedź. Kliknięcie alternatywy kopiuje ją i wpisuje do pola rejestracji.
3. **Generate Rarer Answers** dodaje propozycje do bieżącej listy. **Automatic AI fallback** uzupełnia wyniki, gdy brakuje mocnych przykładów lokalnych i zapisanych propozycji AI. Możesz wyłączyć tę opcję i pracować lokalnie.
4. Po rundzie sprawdź pytanie i odpowiedź w polu **Register game result**, wybierz wynik i kliknij **Save result**. Każde kliknięcie rejestruje rozegranie. Wynik 0 wyklucza odpowiedź przy kolejnych próbach dla tego samego pytania.
5. Przy innym układzie gry użyj **Manual Scan**, zaznacz sam tekst pytania i puść przycisk myszy. Esc anuluje zaznaczenie. Zaznaczenie wewnątrz okna zapisuje także proporcje obszaru przydatne przy kolejnych odczytach. Pytanie można również wpisać i zatwierdzić Enterem.

Automatyczny skan rozpoczyna się przy widocznym oknie Roblox, gdyż został stworzony na bazie nieograniczonego trybu Krillion w grze Roblox. Wykrywanie zatrzymuje się po zminimalizowaniu gry lub przejściu do innej aplikacji, z wyjątkiem samego asystenta. Przesłonięcie panelu może wstrzymać odczyt. Plik `solver.log` zawiera czasy przechwytywania, detekcji, OCR, wyszukiwania i Groq.

## Audyt pierwszej przebudowy aplikacji

### Wyszukiwanie i ranking

W chwili audytu tabela `answers` miała 1 723 073 wiersze, 1018 różnych pytań oraz 98 zapisów oznaczonych jako zweryfikowane. Jej klucz unikatowy obejmuje parę pytanie–odpowiedź. Poprzedni solver pobierał wszystkie pasujące wiersze, wielokrotnie normalizował pytania i sortował wyniki w wątku interfejsu. Dla „Name a news organization” zwracał 98 965 pozycji. Stara normalizacja rozpoznawała już przykład ze stolicą. Dla „Something found at a birthday party” uzyskała 82,7% przy progu 92% i pominęła istniejący wpis.

Nowy solver korzysta z katalogu pytań, dopasowania dokładnego i po normalizacji, RapidFuzz oraz lokalnych wektorów MiniLM. Wagi ONNX i słownik znajdują się w `models/all-MiniLM-L6-v2`. Indeks SQLite zawiera 1018 wektorów, kolejne są wyliczane po dodaniu pytań. Porównanie treści i ograniczeń chroni m.in. przed połączeniem stolicy państwa ze stolicą stanu, różnych regionów, zakresów liczbowych i przeciwstawnych wymagań literowych. Dla wybranych kategorii działa rozszerzanie z węższej kategorii do szerszej. Niejednoznaczne parafrazy mogą wymagać AI lub korekty tekstu.

| Źródło w oknie | Interpretacja |
| --- | --- |
| Roblox | Ostatni zapisany wynik dla tego pytania. Przy kilku rozegraniach również liczba prób i średnia. |
| Archive | Punktacja lub odpowiedź bez punktacji z importu dla tego pytania. |
| Related | Kandydat z innego sformułowania lub zgodnej podkategorii. Etykieta wskazuje pytanie źródłowe. |
| AI | Propozycja modelu, zapisana w SQLite i dostępna po ponownym uruchomieniu. |

Historia kolejnych rozegrań jest dopisywana w tabeli `observations`. Ranking uwzględnia średnią rzeczywistych wyników, wysoko umieszcza sprawdzone odpowiedzi za 85–100 punktów i obniża pozycję słabych odpowiedzi. Pierwotna aplikacja nadpisywała poprzedni wynik danej pary. Do historii można było przenieść 98 obserwacji obecnych w momencie migracji. Wcześniejszych, nadpisanych wartości baza już nie zawierała. Baza jest cały czas aktualizowana bazując na rozgrywkach.

### Detekcja i wątki

Do kalibracji posłużyły trzy dostarczone zrzuty. Win32 lokalizuje widoczne okno gracza, a MSS pobiera obraz jego obszaru klienta. OpenCV szuka w kilku skalach nagłówka „PROMPT”, podpisu pod pytaniem i elementów charakterystycznych dla menu i wyników. Przy nierozpoznanym układzie detektor korzysta także z prostokątów, skupisk tekstu oraz kalibracji ręcznej. Dwie zgodne klatki stabilizują odczyt. Odcisk obrazu ogranicza wywołania RapidOCR do zmienionych obszarów. Kolejność słów pochodzi z położenia na ekranie, co usuwa zaobserwowany błąd przenoszenia „a” na koniec zdania.

OCR, wyszukiwanie i Groq działają poza wątkiem interfejsu. Żądania AI są serializowane, a kontrola identyfikatora pytania pomija opóźniony wynik po edycji lub zmianie rundy. Kontekst AI obejmuje ograniczoną liczbę pasujących przykładów i listę wykluczeń. Odpowiedź przechodzi walidację formatu oraz obsługiwanych warunków literowych i długości. Poprawność faktyczna propozycji AI i przyznana punktacja zależą od gry.

Po HTTP 413 aplikacja jeden raz zmniejsza kontekst i limit generacji. Po 429 respektuje `Retry-After`, a przy dłuższym oczekiwaniu pokazuje czas do następnej próby. Szczegóły znaczenia kodów publikuje dostawca. [Dokumentacja błędów Groq](https://console.groq.com/docs/errors)

### Pomiary w tym środowisku

| Próba | Wynik |
| --- | --- |
| Poprzednia wersja, lokalnie | Stolica 536 ms, przyjęcie 467 ms bez dopasowania, organizacja medialna 785 ms przed wyświetleniem listy. |
| Nowa wersja, 15 powtórzeń na pytanie | Mediany 22 ms dla stolicy, 4 ms dla przyjęcia, 39 ms dla organizacji medialnej, 4 ms dla parafrazy o zwierzęciu gospodarskim. |
| Indeks wektorowy | Pierwsze wyliczenie wektorów 4,29 s, uruchomienie wyszukiwania z gotowym indeksem około 0,25 s. |
| OCR na tym samym obrazie kontrolnym | Poprzednio 4,29 s i 2,89 s, z błędną kolejnością słów. Po zmianie 623 ms przy pierwszym odczycie i 116–134 ms po rozgrzaniu, z poprawną kolejnością. |
| Prywatna sesja Roblox na żywo | Rozpoznano „Name a video game console.” w 268 ms. Wyszukiwanie tego tekstu zajęło 5,4 ms i zwróciło 29 pozycji. Pierwsza to „Epoch Game Pocket Computer”, archiwalne 100 pkt. |
| Rzeczywiste Groq i trwały cache | Dla „Name a horror movie.” osiem nazw w 781 ms. Drugi odczyt z SQLite trwał 1,2 ms. |

Czasy OCR nie obejmują oczekiwania na stabilną klatkę. Opóźnienie Groq jest pomiarem pojedynczego poprawnego żądania. Skuteczność punktowa modeli wymaga obserwacji z kolejnych rozegrań.

### Weryfikacja i kopia danych

W pierwszym audycie czternaście testów obejmowało rzeczywiste zrzuty w trzech skalach, tekst w dwóch wierszach, prywatne odtworzenie kolejnych klatek, zmianę jednej części pytania, deduplikację, błędy 413 i 429, ranking, migrację i zapis przez interfejs. Przy odtworzeniu sekwencji menu–pytanie–wyniki wykonano jeden OCR. Testy zapisują próbne wyniki do odrębnych baz.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Podczas audytu zapisano lokalną kopię sprzed zmian w `backups/pre-upgrade-20261124-225514`. Zawierała spójny zrzut SQLite, wcześniejsze moduły Pythona oraz oba pliki JSON. Kontrola integralności SQLite zwróciła `ok` dla obu baz. SHA-256 zawartości wszystkich oryginalnych wierszy tabeli `answers`, odczytanych w kolejności ID, był identyczny przed migracją i po niej. Konfiguracja Groq pozostała w lokalnym pliku `.env` w katalogu projektu.
