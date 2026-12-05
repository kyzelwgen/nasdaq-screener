"""Evren tanımları: isim ve sektör eşlemeleri (elle).
Nasdaq 50 listesi her çalışmada Nasdaq'tan yeniden çekilir; burada olmayan
yeni bir şirket gelirse isim/sektör Nasdaq verisinden türetilir."""

# Nasdaq 50 için bilinen isim ve sektörler
N50_NAMES = {'AAPL': 'Apple', 'NVDA': 'NVIDIA', 'GOOGL': 'Alphabet (A)', 'MSFT': 'Microsoft', 'AMZN': 'Amazon', 'SPCX': 'SpaceX', 'TSLA': 'Tesla', 'AVGO': 'Broadcom', 'META': 'Meta Platforms', 'ANT': 'Anthropic', 'SKHY': 'SK hynix (ADR)', 'WMT': 'Walmart', 'MU': 'Micron', 'AMD': 'AMD', 'ASML': 'ASML (ADR)', 'COST': 'Costco', 'PLTR': 'Palantir', 'CSCO': 'Cisco', 'PANW': 'Palo Alto Networks', 'INTC': 'Intel', 'CRWD': 'CrowdStrike', 'AMAT': 'Applied Materials', 'TXN': 'Texas Instruments', 'LRCX': 'Lam Research', 'AMGN': 'Amgen', 'NFLX': 'Netflix', 'LIN': 'Linde', 'GILD': 'Gilead', 'KLAC': 'KLA', 'PEP': 'PepsiCo', 'ARM': 'Arm Holdings', 'SHOP': 'Shopify', 'QCOM': 'Qualcomm', 'TMUS': 'T-Mobile US', 'ADI': 'Analog Devices', 'ISRG': 'Intuitive Surgical', 'MRVL': 'Marvell', 'VRTX': 'Vertex', 'STX': 'Seagate', 'APP': 'AppLovin', 'SNY': 'Sanofi (ADR)', 'SNDK': 'Sandisk', 'SBUX': 'Starbucks', 'ADP': 'ADP', 'WDC': 'Western Digital', 'PDD': 'PDD Holdings', 'FTNT': 'Fortinet', 'CME': 'CME Group', 'BKNG': 'Booking', 'MAR': 'Marriott'}

N50_SECTOR = {'AAPL': 'Donanım', 'NVDA': 'Yarı iletken', 'GOOGL': 'İnternet', 'MSFT': 'Yazılım', 'AMZN': 'İnternet', 'SPCX': 'Uzay', 'TSLA': 'Otomotiv', 'AVGO': 'Yarı iletken', 'META': 'İnternet', 'ANT': 'Yazılım', 'SKHY': 'Yarı iletken', 'WMT': 'Perakende', 'MU': 'Yarı iletken', 'AMD': 'Yarı iletken', 'ASML': 'Yarı iletken ekipman', 'COST': 'Perakende', 'PLTR': 'Yazılım', 'CSCO': 'Donanım', 'PANW': 'Siber güvenlik', 'INTC': 'Yarı iletken', 'CRWD': 'Siber güvenlik', 'AMAT': 'Yarı iletken ekipman', 'TXN': 'Yarı iletken', 'LRCX': 'Yarı iletken ekipman', 'AMGN': 'Sağlık', 'NFLX': 'Medya', 'LIN': 'Kimya', 'GILD': 'Sağlık', 'KLAC': 'Yarı iletken ekipman', 'PEP': 'Gıda & içecek', 'ARM': 'Yarı iletken', 'SHOP': 'Yazılım', 'QCOM': 'Yarı iletken', 'TMUS': 'Telekom', 'ADI': 'Yarı iletken', 'ISRG': 'Sağlık', 'MRVL': 'Yarı iletken', 'VRTX': 'Sağlık', 'STX': 'Depolama', 'APP': 'Yazılım', 'SNY': 'Sağlık', 'SNDK': 'Depolama', 'SBUX': 'Restoran', 'ADP': 'Yazılım', 'WDC': 'Depolama', 'PDD': 'İnternet', 'FTNT': 'Siber güvenlik', 'CME': 'Finans', 'BKNG': 'Seyahat', 'MAR': 'Seyahat'}

# Nasdaq API'si başarısız olursa kullanılacak son bilinen liste (piyasa değeri sırasıyla)
N50_FALLBACK = ['AAPL', 'NVDA', 'GOOGL', 'MSFT', 'AMZN', 'SPCX', 'TSLA', 'AVGO', 'META', 'ANT', 'SKHY', 'WMT', 'MU', 'AMD', 'ASML', 'COST', 'PLTR', 'CSCO', 'PANW', 'INTC', 'CRWD', 'AMAT', 'TXN', 'LRCX', 'AMGN', 'NFLX', 'LIN', 'GILD', 'KLAC', 'PEP', 'ARM', 'SHOP', 'QCOM', 'TMUS', 'ADI', 'ISRG', 'MRVL', 'VRTX', 'STX', 'APP', 'SNY', 'SNDK', 'SBUX', 'ADP', 'WDC', 'PDD', 'FTNT', 'CME', 'BKNG', 'MAR']

# Yinelenen hisse sınıfları (aynı şirket)
N50_EXCLUDE = {"GOOG", "GOOGM", "GOOGN", "METAM", "FOXA", "FOX"}

# Yapay zeka evreni: 40 şirket, 6 katman
AI_NAMES = {'NVDA': 'NVIDIA', 'AMD': 'AMD', 'AVGO': 'Broadcom', 'MRVL': 'Marvell', 'TSM': 'TSMC (ADR)', 'ARM': 'Arm Holdings', 'MU': 'Micron', 'SKHY': 'SK hynix (ADR)', 'INTC': 'Intel', 'QCOM': 'Qualcomm', 'ALAB': 'Astera Labs', 'CRDO': 'Credo', 'ASML': 'ASML (ADR)', 'AMAT': 'Applied Materials', 'LRCX': 'Lam Research', 'KLAC': 'KLA', 'SMCI': 'Super Micro', 'DELL': 'Dell', 'ANET': 'Arista Networks', 'VRT': 'Vertiv', 'CLS': 'Celestica', 'CRWV': 'CoreWeave', 'NBIS': 'Nebius', 'ORCL': 'Oracle', 'MSFT': 'Microsoft', 'GOOGL': 'Alphabet', 'AMZN': 'Amazon', 'META': 'Meta Platforms', 'ANT': 'Anthropic', 'PLTR': 'Palantir', 'SNOW': 'Snowflake', 'NOW': 'ServiceNow', 'CRM': 'Salesforce', 'AI': 'C3.ai', 'SOUN': 'SoundHound AI', 'PATH': 'UiPath', 'BBAI': 'BigBear.ai', 'TEM': 'Tempus AI', 'APP': 'AppLovin', 'DDOG': 'Datadog'}

AI_CAT = {'NVDA': 'Çip', 'AMD': 'Çip', 'AVGO': 'Çip', 'MRVL': 'Çip', 'TSM': 'Çip', 'ARM': 'Çip', 'MU': 'Çip', 'SKHY': 'Çip', 'INTC': 'Çip', 'QCOM': 'Çip', 'ALAB': 'Çip', 'CRDO': 'Çip', 'ASML': 'Çip ekipmanı', 'AMAT': 'Çip ekipmanı', 'LRCX': 'Çip ekipmanı', 'KLAC': 'Çip ekipmanı', 'SMCI': 'Sunucu & ağ', 'DELL': 'Sunucu & ağ', 'ANET': 'Sunucu & ağ', 'VRT': 'Veri merkezi altyapısı', 'CLS': 'Sunucu & ağ', 'CRWV': 'GPU bulutu', 'NBIS': 'GPU bulutu', 'ORCL': 'Bulut', 'MSFT': 'Bulut & model', 'GOOGL': 'Bulut & model', 'AMZN': 'Bulut & model', 'META': 'Model', 'ANT': 'Model', 'PLTR': 'Yazılım', 'SNOW': 'Yazılım', 'NOW': 'Yazılım', 'CRM': 'Yazılım', 'AI': 'Yazılım', 'SOUN': 'Yazılım', 'PATH': 'Yazılım', 'BBAI': 'Yazılım', 'TEM': 'Yazılım', 'APP': 'Yazılım', 'DDOG': 'Yazılım'}

SECTOR_TR = {
    "Technology": "Teknoloji", "Health Care": "Sağlık", "Consumer Discretionary": "Tüketici",
    "Consumer Staples": "Temel tüketim", "Finance": "Finans", "Industrials": "Sanayi",
    "Telecommunications": "Telekom", "Energy": "Enerji", "Utilities": "Kamu hizmetleri",
    "Real Estate": "Gayrimenkul", "Basic Materials": "Hammadde", "Miscellaneous": "Diğer",
}
