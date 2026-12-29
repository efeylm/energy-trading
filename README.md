# ⚡ P2P Energy Trading

**Yerel enerji piyasalarında pekiştirmeli öğrenme tabanlı fiyatlandırma stratejileri**

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-013243?logo=numpy)

Çatısında güneş paneli olan haneler, fazla enerjilerini şebekeye düşük tarifeden (FiT) vermek yerine komşularına, perakende tarifenin (ToU) altında bir fiyattan satabilir. Ancak herkes fiyatını diğerlerinin değerlemesini bilmeden belirlemek zorundadır.

Bu depo, *Reinforcement Learning Based Pricing Strategies in Local Energy Markets* başlıklı makale çalışmasının simülatörünü, deneylerini ve sonuçlarını içerir. İki soruyu inceler: Öğrenen ajanlar ne kadar yerel ticaret sağlayabilir ve kazanç alıcılarla satıcılar arasında nasıl paylaşılır?

## Öne çıkan sonuçlar

- **REINFORCE**, mümkün olan yerel ticaretin **%96–99**'unu, **Q-Learning %83–86**'sını gerçekleştirir. Rastgele fiyat veren baseline %62–65'te kalır.
- Alıcı maliyeti Q-Learning ile **%1,5–2,5**, REINFORCE ile **%2,6–5,2** düşer.
- Satıcı geliri de artar; ancak en küçük toplulukta bu artış, eğitimler arası değişkenliğin içindedir.
- Q-Learning, REINFORCE'a göre yaklaşık **16–17 kat** daha hızlı eğitilir.

## Piyasa modeli

```mermaid
flowchart LR
    A["Yük ve PV<br/>profilleri"] --> B{"Net enerji"}
    B -->|"açık"| C["Alıcı teklifi"]
    B -->|"fazla"| D["Satıcı teklifi"]
    C --> E["Çift taraflı<br/>açık artırma"]
    D --> E
    E -->|"eşleşen"| F["P2P ticaret"]
    E -->|"eşleşmeyen"| G["Şebeke<br/>ToU / FiT"]
```

- Bir gün, 30 dakikalık **48 adımdan** oluşur.
- En yüksek alış teklifi en düşük satış teklifiyle eşleşir; takas fiyatı ikisinin **orta noktasıdır**.
- Eşleşmeyen talep şebekeden **ToU = 0,28 $/kWh** ile alınır, eşleşmeyen fazla **FiT = 0,06 $/kWh** ile şebekeye satılır.
- Talep esnek değildir ve depolama yoktur. Ajanlar miktarı değil, yalnızca fiyatı seçer.

Yerel olarak satılan her kWh, topluluğun şebekeye net ödemesini `ToU − FiT = 0,22 $` azaltır. Takas fiyatı bu kazancın nasıl paylaşılacağını belirler.

## Fiyatlandırma stratejileri

| Strateji | Gözlem | Fiyat kararı | Kod |
| --- | --- | --- | --- |
| **Zero-Intelligence (ZI)** | Yok | FiT ile ToU arasında rastgele | [`random_agent.py`](src/random_agent.py) |
| **Tablo tabanlı Q-Learning** | Zaman ve net enerji (rol başına 12 durum) | 15 ayrık seviye | [`ql_agent.py`](src/ql_agent.py) |
| **REINFORCE** | Zaman, net enerji, son fiyat ve 12 adımlık fiyat geçmişi | Sinir ağıyla sürekli fiyat | [`reinforce_agent.py`](src/reinforce_agent.py) |

## Sonuçlar

Deneylerde 300 Ausgrid hanesinin ölçümleri kullanılmıştır. Değerlendirme, haneleri ve günleri eğitimde hiç kullanılmamış 73 senaryoda yapılmıştır. Öğrenen stratejiler için değerler beş tohumun ortalaması ± standart sapmasıdır.

### Yerel eşleşme verimliliği

Gerçekleşen P2P ticaretin, fiziksel olarak mümkün olan en yüksek P2P ticarete oranı (%):

| Topluluk (üretici + tüketici) | ZI | Q-Learning | REINFORCE |
| --- | ---: | ---: | ---: |
| 4 + 4 | 61,9 | 83,2 ± 5,0 | **97,3 ± 5,2** |
| 10 + 10 | 63,8 | 84,4 ± 2,5 | **98,7 ± 1,4** |
| 20 + 20 | 64,5 | 86,4 ± 3,8 | **98,1 ± 1,7** |
| 10 + 20 | 63,3 | 82,7 ± 2,4 | **96,3 ± 3,3** |

![Topluluk büyüklüğüne göre eşleşme verimliliği](results_ausgrid/fig_eta_by_population.png)

### Referans topluluk (4 + 4)

| Metrik | ZI | Q-Learning | REINFORCE |
| --- | ---: | ---: | ---: |
| P2P ticaret (kWh) | 703,7 | 945,3 ± 56,9 | **1105,1 ± 59,5** |
| Ortalama P2P fiyatı ($/kWh) | 0,172 | 0,157 ± 0,018 | 0,135 ± 0,018 |
| Satıcı geliri ($) | 188,84 | **202,34 ± 19,32** | 192,55 ± 17,48 |
| Alıcı maliyeti ($) | 1428,97 | 1392,78 ± 13,92 | **1355,22 ± 22,00** |

### Diğer bulgular

- **Kazancın paylaşımı:** Dengeli topluluklarda Q-Learning satıcılar, REINFORCE alıcılar için daha avantajlıdır. Tüketicilerin çoğunlukta olduğu 10 + 20 topluluğunda kazanç satıcılara doğru kayar.
- **Girdi ablasyonu:** REINFORCE, yalnızca zaman ve net enerjiyi gördüğünde de Q-Learning'i 14,5–16,3 yüzde puan geçer. Fark, ek fiyat bilgisinden kaynaklanmaz.
- **Şoklar:** Talep iki katına çıkınca Q-Learning'in takas fiyatı yükselir, PV üretimi iki katına çıkınca düşer.

Tüm tablolar: [ana deneyler](results_ausgrid/summary.txt) · [ablasyon](ablation/results_ausgrid/ablation_summary.txt) · [talep şoku](shock_results_ausgrid/shock_summary_seeds.txt) · [arz şoku](supply_shock_results_ausgrid/supply_shock_summary_seeds.txt)

## Kurulum

```bash
git clone https://github.com/efeylm/energy-trading.git
cd energy-trading
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

GPU gerekmez. Bu README'nin anlattığı kod `ausgrid-real` dalındadır; gerekirse önce `git switch ausgrid-real` ile o dala geçin.

## Kullanım

Komutları deponun kök dizininde çalıştırın. Makaledeki sonuçlar için **`--profiles ausgrid`** gereklidir; varsayılan profiller sentetiktir.

Veri ve senaryo kontrolleri:

```bash
python -m src.ausgrid_selfcheck
```

Küçük bütçeli hızlı deneme:

```bash
python -m src.run_experiments --profiles ausgrid --smoke
```

Ana deneylerin planını görme (hiçbir şey eğitmez):

```bash
python -m src.run_experiments --profiles ausgrid --dry-run
```

Ana deneyleri baştan çalıştırma:

```bash
python -m src.run_experiments --profiles ausgrid --out results_yeni
```

> Sonuç dosyası zaten bulunan işler atlanır. Depodaki sonuçlar yerine sıfırdan eğitim yapmak için yukarıdaki gibi yeni bir çıktı dizini verin. 47 iş toplam yaklaşık 20 CPU-saat sürer.

Talep şoku deneyi (arz şoku için `--shock supply`):

```bash
python -m src.experiment_shock --profiles ausgrid --shock demand --out shock_yeni
```

Girdi ablasyonu:

```bash
python -m ablation.run_all --profiles ausgrid --populations 4+4,10+10 --out ablation_yeni
```

Deney tasarımı ve uzun koşuların yönetimi için [EXPERIMENTS.md](EXPERIMENTS.md) dosyasına bakın.

## Proje yapısı

```text
├── src/                            # Simülatör, ajanlar ve ana deneyler
│   ├── market.py                   # Çift taraflı açık artırma
│   ├── environment.py              # Gün döngüsü ve şebeke mutabakatı
│   ├── ausgrid_profiles.py         # Ausgrid profilleri, eğitim/test ayrımı
│   ├── profiles.py                 # Sentetik profiller
│   ├── *_agent.py                  # Fiyatlandırma stratejileri
│   ├── run_experiments.py          # Ana deney koşucusu
│   └── experiment_shock.py         # Talep ve arz şokları
├── ablation/                       # Girdi ablasyonu
├── shock_lab/                      # Yan deney: yeniden eğitimsiz şok uyumu
├── results_ausgrid/                # Makaledeki ana sonuçlar
├── shock_results_ausgrid/          # Talep şoku sonuçları
├── supply_shock_results_ausgrid/   # Arz şoku sonuçları
├── results/, *shock_results/       # Sentetik profilli önceki sonuçlar
├── data/ausgrid/                   # Ham Ausgrid verisi
└── paper/                          # Makale belgeleri
```

## Kaynaklar

- **Veri:** Ausgrid Solar Home Electricity Data, 1 Temmuz 2011 – 30 Haziran 2012
- **Referans çalışma:** Qiu vd., *Multi-Agent Reinforcement Learning for Automated Peer-to-Peer Energy Trading in Double-Side Auction Market*, IJCAI-21
