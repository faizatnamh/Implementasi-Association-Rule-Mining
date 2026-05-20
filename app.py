import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io
import os

# Konfigurasi Halaman Utama Streamlit
st.set_page_config(
    page_title="Pusat Analisis Keranjang Belanja dan Rekomendasi",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Kustomisasi CSS untuk Tampilan Premium dan Bersih (Tanpa Emotikon)
st.markdown("""
<style>
    /* Desain Latar Belakang dan Font */
    body {
        background-color: #F8FAFC;
        color: #1E293B;
    }
    
    /* Panel Hero Utama */
    .hero-container {
        background: linear-gradient(135deg, #1E3A8A 0%, #3B82F6 100%);
        padding: 40px;
        border-radius: 16px;
        color: white;
        margin-bottom: 30px;
        box-shadow: 0 10px 15px -3px rgba(59, 130, 246, 0.1);
    }
    .hero-title {
        font-size: 32px;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .hero-subtitle {
        font-size: 15px;
        opacity: 0.9;
        margin-top: 10px;
        font-weight: 400;
        line-height: 1.6;
    }
    
    /* Kartu Ringkasan KPI */
    .kpi-card {
        background: white;
        padding: 24px;
        border-radius: 12px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        border-bottom: 4px solid #3B82F6;
        transition: transform 0.2s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
    }
    .kpi-title {
        font-size: 13px;
        color: #64748B;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .kpi-value {
        font-size: 26px;
        color: #0F172A;
        font-weight: 700;
        margin-top: 8px;
    }
    
    /* Desain Kartu Bundling Produk */
    .bundle-coupon {
        background: linear-gradient(135deg, #F1F5F9 0%, #F8FAFC 100%);
        padding: 20px;
        border-radius: 12px;
        border: 2px dashed #CBD5E1;
        margin-bottom: 16px;
        position: relative;
        overflow: hidden;
    }
    .bundle-badge {
        position: absolute;
        right: -15px;
        top: 15px;
        background: #10B981;
        color: white;
        padding: 4px 20px;
        transform: rotate(30deg);
        font-size: 9px;
        font-weight: bold;
        letter-spacing: 1px;
    }
    .bundle-items {
        font-size: 17px;
        font-weight: 700;
        color: #1E3A8A;
        margin: 8px 0;
    }
    
    /* Box Edukasi dan Petunjuk */
    .edu-box {
        background-color: #EFF6FF;
        border-left: 5px solid #2563EB;
        padding: 15px;
        border-radius: 0 8px 8px 0;
        margin-bottom: 20px;
    }
    
    /* Tab Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #E2E8F0;
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
        color: #475569;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #2563EB !important;
        color: white !important;
    }
</style>
""", unsafe_allow_html=True)

# Memeriksa ketersediaan library mlxtend untuk algoritma Apriori
try:
    from mlxtend.frequent_patterns import apriori, association_rules
    MLXTEND_AVAILABLE = True
except ImportError:
    MLXTEND_AVAILABLE = False

# Fungsi Pembuatan Data Sampel Toko Kelontong
def generate_mock_data():
    np.random.seed(42)
    items = [
        "Kopi Arabika", "Gula Pasir", "Susu Kental Manis", "Roti Tawar", 
        "Mentega Butter", "Mie Instan Soto", "Saus Cabai Pedas", 
        "Teh Celup", "Sabun Mandi Cair", "Sampo Herbal"
    ]
    data = []
    invoice_num = 10001
    
    for _ in range(500):
        r = np.random.rand()
        chosen_items = []
        if r < 0.25:
            chosen_items = ["Kopi Arabika", "Gula Pasir"]
            if np.random.rand() > 0.5: 
                chosen_items.append("Susu Kental Manis")
        elif r < 0.5:
            chosen_items = ["Roti Tawar", "Mentega Butter"]
            if np.random.rand() > 0.4: 
                chosen_items.append("Susu Kental Manis")
        elif r < 0.7:
            chosen_items = ["Mie Instan Soto", "Saus Cabai Pedas"]
        else:
            chosen_items = list(np.random.choice(items, size=np.random.randint(1, 4), replace=False))
            
        for item in chosen_items:
            data.append({
                "Invoice": str(invoice_num),
                "StockCode": f"SC_{item.replace(' ', '_').upper()}",
                "Description": item,
                "Quantity": np.random.randint(1, 8),
                "InvoiceDate": "12/1/11 08:30",
                "Price": np.round(np.random.uniform(5000, 25000), 0),
                "Customer ID": str(np.random.randint(12000, 18000)),
                "Country": "Indonesia"
            })
        invoice_num += 1
    return pd.DataFrame(data)

# Panel Utama Atas (Tanpa Emotikon)
st.markdown("""
<div class="hero-container">
    <div class="hero-title">Market Basket Planner Pro</div>
    <div class="hero-subtitle">Analisis perilaku transaksi konsumen untuk merancang kombinasi produk bundling terbaik serta menyusun strategi tata letak produk berdasarkan kaidah Association Rule Mining (Apriori).</div>
</div>
""", unsafe_allow_html=True)

# Panel Samping (Sidebar) untuk Pengaturan Parameter
st.sidebar.markdown("### Pengaturan Analisis")

# Bagian 1: Pemilihan Sumber Data
with st.sidebar.expander("1. Sumber Dataset", expanded=True):
    upload_option = st.radio(
        "Pilih Sumber Transaksi:",
        ("Dataset Retail Default (Online Retail)", "Unggah File Baru (.csv / .xlsx)", "Gunakan Data Sampel"),
        help="Gunakan file transaksi bawaan atau unggah file penjualan milik Anda sendiri."
    )

default_filename = "Salinan dari online_retail_II.xlsx - Year 2010-2011.csv"
raw_data = None

if upload_option == "Dataset Retail Default (Online Retail)":
    if os.path.exists(default_filename):
        @st.cache_data
        def load_default_csv():
            return pd.read_csv(default_filename, dtype={"Invoice": str, "StockCode": str, "Customer ID": str})
        raw_data = load_default_csv()
        st.sidebar.success("Sistem berhasil memuat dataset default.")
    else:
        st.sidebar.error("Dataset default tidak ditemukan di direktori kerja.")
        st.sidebar.info("Gunakan opsi Unggah File Baru atau jalankan sistem menggunakan Data Sampel.")

elif upload_option == "Unggah File Baru (.csv / .xlsx)":
    uploaded_file = st.file_uploader("Unggah berkas transaksi di bawah ini", type=["csv", "xlsx"])
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith(".csv"):
                raw_data = pd.read_csv(uploaded_file, dtype={"Invoice": str, "StockCode": str, "Customer ID": str})
            else:
                raw_data = pd.read_excel(uploaded_file, dtype={"Invoice": str, "StockCode": str, "Customer ID": str})
            st.sidebar.success("Berkas berhasil diunggah.")
        except Exception as e:
            st.sidebar.error(f"Gagal memuat berkas: {e}")

else:
    raw_data = generate_mock_data()
    st.sidebar.info("Menjalankan sistem menggunakan data simulasi transaksi kelontong.")

# Bagian 2: Batas Batas Parameter Penilaian Hubungan
with st.sidebar.expander("2. Kriteria Aturan Asosiasi", expanded=True):
    min_support = st.slider(
        "Kombinasi Sering Muncul (Min. Support)",
        0.001, 0.20, 0.02, step=0.001,
        help="Persentase minimal kombinasi barang muncul di seluruh riwayat transaksi."
    )
    
    min_confidence = st.slider(
        "Tingkat Keyakinan Hubungan (Min. Confidence)",
        0.1, 1.0, 0.5, step=0.05,
        help="Tingkat kepastian hubungan. Nilai 0.5 berarti 50 persen dari pembeli produk pertama dipastikan membeli produk kedua."
    )
    
    min_lift = st.slider(
        "Kekuatan Hubungan (Min. Lift Ratio)",
        1.0, 5.0, 1.2, step=0.1,
        help="Mengukur apakah hubungan antarproduk tersebut valid. Nilai di atas 1.0 menunjukkan korelasi positif yang kuat."
    )

# Bagian 3: Optimasi Performa Ukuran Dataset
if raw_data is not None:
    with st.sidebar.expander("3. Pengaturan Kecepatan"):
        if "Country" in raw_data.columns:
            countries = sorted(raw_data["Country"].dropna().unique().tolist())
            default_index = countries.index("Germany") if "Germany" in countries else 0
            selected_country = st.selectbox(
                "Saring Wilayah Transaksi:", 
                ["Semua"] + countries, 
                index=default_index + 1 if "Germany" in countries else 0
            )
        else:
            selected_country = "Semua"
            
        limit_rows = st.checkbox("Batasi Baris Data untuk Kecepatan", value=True)
        max_rows = st.number_input(
            "Maksimal Baris Analisis:", 
            min_value=1000, 
            max_value=500000, 
            value=30000, 
            step=5000, 
            disabled=not limit_rows
        )

    # Pra-pemrosesan Data Otomatis (Cleaning)
    @st.cache_data
    def preprocess_data(df, country_filter, max_rows_limit):
        df_clean = df.copy()
        df_clean = df_clean.dropna(subset=['Invoice', 'Description'])
        df_clean['Description'] = df_clean['Description'].astype(str).str.strip()
        df_clean['Invoice'] = df_clean['Invoice'].astype(str).str.strip()
        
        # Hapus transaksi pembatalan (Invoice diawali karakter C)
        df_clean = df_clean[~df_clean['Invoice'].str.startswith('C', na=False)]
        
        if 'Quantity' in df_clean.columns:
            df_clean = df_clean[df_clean['Quantity'] > 0]
        if 'Price' in df_clean.columns:
            df_clean['Price'] = df_clean['Price'].astype(str).str.replace(',', '.').astype(float)
            df_clean = df_clean[df_clean['Price'] > 0]
            
        if country_filter != "Semua" and "Country" in df_clean.columns:
            df_clean = df_clean[df_clean['Country'] == country_filter]
            
        if max_rows_limit and len(df_clean) > max_rows_limit:
            df_clean = df_clean.head(max_rows_limit)
            
        return df_clean

    with st.spinner("Memproses penyaringan dan pembersihan data transaksi..."):
        cleaned_data = preprocess_data(raw_data, selected_country, max_rows if limit_rows else None)

    # Box Petunjuk Penggunaan Layanan (Tanpa Emotikon)
    st.markdown("""
    <div class="edu-box">
        <strong>Panduan Membaca Dashboard Analisis:</strong><br/>
        1. Evaluasi ringkasan performa penjualan produk Anda pada tab <strong>Ringkasan Penjualan</strong>.<br/>
        2. Pelajari kecenderungan perilaku belanja kombinasi produk konsumen pada tab <strong>Pola Pembelian Konsumen</strong>.<br/>
        3. Terapkan rekomendasi paket promo serta perbaikan penataan lokasi produk pada tab <strong>Strategi Rekomendasi Bisnis</strong>.
    </div>
    """, unsafe_allow_html=True)

    # Tab Navigasi Aplikasi (Tanpa Emotikon)
    tab_summary, tab_rules, tab_recommend, tab_raw = st.tabs([
        "Ringkasan Penjualan", 
        "Pola Pembelian Konsumen", 
        "Strategi Rekomendasi Bisnis", 
        "Eksplorasi Data"
    ])

    # ----------------------------------------------------
    # TAB 1: RINGKASAN PENJUALAN
    # ----------------------------------------------------
    with tab_summary:
        st.subheader("Metrik Kunci Penjualan")
        
        total_transactions = cleaned_data['Invoice'].nunique()
        total_products = cleaned_data['Description'].nunique()
        total_items_sold = cleaned_data['Quantity'].sum() if 'Quantity' in cleaned_data.columns else len(cleaned_data)
        avg_basket_size = np.round(len(cleaned_data) / total_transactions, 1) if total_transactions > 0 else 0
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""
            <div class="kpi-card" style="border-bottom-color: #3B82F6;">
                <div class="kpi-title">Total Transaksi (Struk)</div>
                <div class="kpi-value">{total_transactions:,}</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="kpi-card" style="border-bottom-color: #10B981;">
                <div class="kpi-title">Jenis Barang Unik</div>
                <div class="kpi-value">{total_products:,}</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class="kpi-card" style="border-bottom-color: #F59E0B;">
                <div class="kpi-title">Jumlah Unit Barang Terjual</div>
                <div class="kpi-value">{int(total_items_sold):,}</div>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
            <div class="kpi-card" style="border-bottom-color: #8B5CF6;">
                <div class="kpi-title">Rata-rata Produk per Transaksi</div>
                <div class="kpi-value">{avg_basket_size} item</div>
            </div>
            """, unsafe_allow_html=True)

        st.write("")
        st.write("")

        col_chart_left, col_chart_right = st.columns([2, 1])
        
        with col_chart_left:
            st.markdown("#### Grafik 10 Produk Terpopuler")
            top_products = cleaned_data['Description'].value_counts().head(10)
            
            fig, ax = plt.subplots(figsize=(10, 5))
            sns.barplot(x=top_products.values, y=top_products.index, palette="Blues_r", ax=ax)
            ax.set_xlabel("Frekuensi Kemunculan dalam Transaksi", fontsize=10, fontweight='bold', color='#475569')
            ax.set_ylabel("")
            ax.tick_params(labelsize=10)
            sns.despine(left=True, bottom=True)
            plt.tight_layout()
            st.pyplot(fig)
            
        with col_chart_right:
            st.markdown("#### Daftar Produk Kurang Diminati (Potensi Dead Stock)")
            st.caption("Barang dengan tingkat perputaran penjualan terendah yang direkomendasikan masuk dalam program cuci gudang.")
            bottom_products = cleaned_data['Description'].value_counts().tail(10).reset_index()
            bottom_products.columns = ['Nama Produk', 'Jumlah Penjualan']
            st.dataframe(bottom_products.style.background_gradient(cmap='Reds_r', subset=['Jumlah Penjualan']), use_container_width=True, hide_index=True)

    # ----------------------------------------------------
    # TAB 2: ATURAN ASOSIASI (APRIORI)
    # ----------------------------------------------------
    with tab_rules:
        st.markdown("""
        <div style="background-color: #F8FAFC; border: 1px solid #E2E8F0; padding: 20px; border-radius: 12px; margin-bottom: 25px;">
            <h4 style="margin-top: 0; color: #1E3A8A;">Kamus Istilah Analisis Keranjang Belanja</h4>
            <ul style="margin-bottom: 0;">
                <li><strong>Popularitas Paket (Support):</strong> Rasio seberapa sering kombinasi produk ini dibeli bersama-sama dari keseluruhan transaksi belanja konsumen.</li>
                <li><strong>Tingkat Keyakinan Hubungan (Confidence):</strong> Seberapa besar kemungkinan pembeli barang pertama juga akan langsung mengambil barang kedua.</li>
                <li><strong>Kekuatan Hubungan (Lift):</strong> Indikator kekuatan ketergantungan antarproduk. Nilai di atas 1.0 membuktikan hubungan kombinasi tersebut valid dan bukan faktor kebetulan acak.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        if not MLXTEND_AVAILABLE:
            st.error("Pustaka mlxtend belum terinstal di lingkungan kerja server Anda. Harap jalankan perintah instalasi terlebih dahulu.")
        else:
            with st.spinner("Memproses analisis asosiasi produk belanja menggunakan aturan Apriori..."):
                basket = (cleaned_data
                          .groupby(['Invoice', 'Description'])['Quantity']
                          .sum().unstack().reset_index().fillna(0)
                          .set_index('Invoice'))
                
                def encode_units(x):
                    return x > 0
                
                basket_sets = basket.applymap(encode_units)
                
                try:
                    frequent_itemsets = apriori(basket_sets, min_support=min_support, use_colnames=True)
                    
                    if not frequent_itemsets.empty:
                        rules = association_rules(frequent_itemsets, metric="lift", min_threshold=min_lift)
                        rules = rules[rules['confidence'] >= min_confidence]
                        
                        if not rules.empty:
                            rules['antecedents_str'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
                            rules['consequents_str'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))
                            
                            display_rules = rules[['antecedents_str', 'consequents_str', 'support', 'confidence', 'lift']].copy()
                            display_rules.columns = [
                                'Jika Membeli Produk A', 'Maka Kemungkinan Membeli Produk B', 
                                'Popularitas Paket (Support)', 'Tingkat Keyakinan (Confidence)', 'Kekuatan Hubungan (Lift)'
                            ]
                            
                            search_item = st.text_input("Pencarian Aturan Berdasarkan Nama Barang:", "", placeholder="Ketik nama barang...")
                            
                            if search_item:
                                display_rules = display_rules[
                                    display_rules['Jika Membeli Produk A'].str.contains(search_item, case=False, na=False) |
                                    display_rules['Maka Kemungkinan Membeli Produk B'].str.contains(search_item, case=False, na=False)
                                ]
                            
                            st.markdown(f"Berhasil mengidentifikasi {len(display_rules)} aturan asosiasi belanja yang memenuhi standar parameter Anda:")
                            st.dataframe(
                                display_rules.sort_values(by="Kekuatan Hubungan (Lift)", ascending=False).style.background_gradient(cmap="Blues", subset=['Tingkat Keyakinan (Confidence)', 'Kekuatan Hubungan (Lift)']), 
                                use_container_width=True,
                                hide_index=True
                            )
                            
                            # Visualisasi Scatter Plot Sebaran Hubungan
                            st.write("")
                            st.markdown("#### Peta Distribusi Hubungan Antarproduk")
                            fig, ax = plt.subplots(figsize=(8, 4.5))
                            scatter = ax.scatter(rules['support'], rules['confidence'], c=rules['lift'], cmap='coolwarm', alpha=0.85, s=rules['lift']*60)
                            fig.colorbar(scatter, label='Kekuatan Hubungan (Lift Ratio)')
                            ax.set_xlabel('Popularitas Paket (Support)', fontsize=10)
                            ax.set_ylabel('Tingkat Keyakinan (Confidence)', fontsize=10)
                            ax.set_title('Peta Distribusi Aturan Belanja Konsumen', fontsize=11, fontweight='bold', color='#1E293B')
                            sns.despine()
                            st.pyplot(fig)
                            
                        else:
                            st.warning("Tidak ditemukan pola hubungan yang memenuhi kriteria batas minimal Confidence atau Lift Anda. Silakan turunkan nilai parameter pada panel samping.")
                    else:
                        st.warning("Tidak ditemukan kombinasi produk yang memenuhi kriteria batas Support Anda. Silakan turunkan nilai parameter Kombinasi Sering Muncul pada panel samping.")
                except Exception as e:
                    st.error(f"Gagal melakukan kalkulasi data: {e}")

    # ----------------------------------------------------
    # TAB 3: STRATEGI REKOMENDASI DAN RENCANA BISNIS
    # ----------------------------------------------------
    with tab_recommend:
        st.subheader("Formulasi Strategi Penjualan dan Tata Letak Produk")
        
        if 'rules' in locals() and not rules.empty:
            top_rules = rules.sort_values(by="lift", ascending=False).head(5)
            
            col_strat_l, col_strat_r = st.columns([1, 1])
            
            with col_strat_l:
                st.markdown("### Paket Bundling Produk yang Direkomendasikan")
                st.write("Hubungkan barang-barang di bawah ini ke dalam satu paket penjualan hemat khusus untuk mendongkrak rata-rata penjualan per transaksi toko.")
                
                for index, row in top_rules.iterrows():
                    ant = row['antecedents_str']
                    con = row['consequents_str']
                    lift_val = round(row['lift'], 2)
                    conf_val = round(row['confidence'] * 100, 1)
                    
                    st.markdown(f"""
                    <div class="bundle-coupon">
                        <div class="bundle-badge">REKOMENDASI</div>
                        <div style="font-size: 11px; color: #64748B; font-weight: bold; text-transform: uppercase;">Paket Sinergi Tinggi</div>
                        <div class="bundle-items">{ant} dan {con}</div>
                        <div style="margin-top: 8px; font-size: 13px; color: #475569;">
                            • Akurasi Hubungan Belanja: {conf_val}% konsumen yang membeli {ant} juga ikut mengambil {con}.<br/>
                            • Nilai Pengaruh Nyata: Hubungan ini {lift_val} kali lebih kuat dibanding transaksi acak produk tunggal.<br/>
                            • Saran Eksekusi: Buat harga khusus promo bundel hemat jika kedua item ini dibeli secara bersamaan.
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
            with col_strat_r:
                st.markdown("### Panduan Operasional Penataan Rak dan Promosi Kasir")
                st.write("Implementasi praktis berbasis data di dalam area operasional retail fisik maupun digital:")
                
                st.markdown("""
                <div style="background-color: white; border: 1px solid #E2E8F0; padding: 18px; border-radius: 12px; margin-bottom: 15px; border-left: 5px solid #3B82F6;">
                    <strong style="color: #1E3A8A; font-size: 15px;">Taktik Rekomendasi Kasir (Cross-selling)</strong><br/>
                    Berikan instruksi atau skrip khusus bagi staf kasir untuk menawarkan produk pelengkap tepat sebelum proses transaksi struk selesai.<br/>
                    <em>"Pelanggan lain yang mengambil barang ini biasanya menambahkan produk pelengkap berikut. Apakah Anda ingin menambahkannya mumpung ada penawaran khusus?"</em>
                </div>
                
                <div style="background-color: white; border: 1px solid #E2E8F0; padding: 18px; border-radius: 12px; margin-bottom: 15px; border-left: 5px solid #10B981;">
                    <strong style="color: #047857; font-size: 15px;">Manajemen Tata Letak Lorong Toko (Cross-Aisle Navigation)</strong><br/>
                    Letakkan salah satu produk di area tengah lorong terdalam dan letakkan pasangannya di rak ujung luar jalur keluar. Struktur navigasi ini memaksa pembeli mengitari lorong-lorong lain, meningkatkan potensi terciptanya pembelian barang lain secara tidak terencana.
                </div>
                """, unsafe_allow_html=True)
                
                # Sinergi produk lambat laku dengan produk populer teratas
                if 'bottom_products' in locals() and len(bottom_products) > 0 and len(top_products) > 0:
                    slow_item = bottom_products.iloc[0]['Nama Produk']
                    fast_item = top_products.index[0]
                    st.markdown(f"""
                    <div style="background-color: white; border: 1px solid #E2E8F0; padding: 18px; border-radius: 12px; border-left: 5px solid #EF4444;">
                        <strong style="color: #B91C1C; font-size: 15px;">Penyelamatan Stok Lambat Terjual (Dead Stock Clearance)</strong><br/>
                        Jual produk lambat laku <strong>"{slow_item}"</strong> dengan sistem diskon subsidi bersama produk paling populer <strong>"{fast_item}"</strong> untuk mempercepat pengosongan gudang dan menekan kerugian tertahannya modal barang.
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.info("Silakan tentukan atau ubah nilai parameter kriteria aturan asosiasi pada panel samping agar taktik strategi penjualan dapat ditampilkan.")

    # ----------------------------------------------------
    # TAB 4: DATA EKSPLORASI
    # ----------------------------------------------------
    with tab_raw:
        st.subheader("Data Riwayat Transaksi Hasil Filter")
        st.write("Sampel data transaksi retail setelah melalui fase pembersihan otomatis oleh sistem:")
        st.dataframe(cleaned_data.head(100), use_container_width=True)
        
        # Ekspor Data Transaksi Bersih ke CSV
        csv_buffer = io.StringIO()
        cleaned_data.head(2000).to_csv(csv_buffer, index=False)
        st.download_button(
            label="Unduh Dataset Bersih (Maksimal 2000 Baris)",
            data=csv_buffer.getvalue(),
            file_name="data_transaksi_bersih_apriori.csv",
            mime="text/csv"
        )
else:
    st.info("Harap tentukan atau unggah dataset penjualan Anda pada bagian pengaturan bilah samping kiri untuk memulai proses analisis keranjang belanja.")