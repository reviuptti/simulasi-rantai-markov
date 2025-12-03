import streamlit as st
import numpy as np
import scipy.linalg as la
import pandas as pd
import matplotlib.pyplot as plt

# --- Judul Halaman ---
st.set_page_config(page_title="Simulasi Rantai Markov", layout="wide")
st.title("⏱️ Simulasi Rantai Markov: Fokus vs Distraksi")
st.markdown("Aplikasi untuk memprediksi probabilitas keadaan (Fokus, Distraksi, Rehat) seiring waktu.")

# --- Sidebar: Input Nilai Lambda ---
st.sidebar.header("Konfigurasi Laju Transisi (λ)")
st.sidebar.info("Masukkan nilai laju perpindahan antar state di bawah ini.")

# Input menggunakan Streamlit number_input
l_01 = st.sidebar.number_input("Fokus -> Distraksi (λ01)", value=0.5, step=0.1)
l_02 = st.sidebar.number_input("Fokus -> Rehat (λ02)", value=0.2, step=0.1)
st.sidebar.markdown("---")
l_10 = st.sidebar.number_input("Distraksi -> Fokus (λ10)", value=1.0, step=0.1)
l_12 = st.sidebar.number_input("Distraksi -> Rehat (λ12)", value=0.1, step=0.1)
st.sidebar.markdown("---")
l_20 = st.sidebar.number_input("Rehat -> Fokus (λ20)", value=4.0, step=0.1)
l_21 = st.sidebar.number_input("Rehat -> Distraksi (λ21)", value=1.0, step=0.1)

# Tombol untuk menjalankan simulasi
run_button = st.sidebar.button("Jalankan Simulasi", type="primary")

if run_button:
    # --- 1. Persiapan Model ---
    states = {0: "Fokus", 1: "Distraksi", 2: "Rehat"}
    
    # Hitung nilai diagonal
    q00 = -(l_01 + l_02)
    q11 = -(l_10 + l_12)
    q22 = -(l_20 + l_21)

    Q = np.array([
        [q00, l_01, l_02],
        [l_10, q11, l_12],
        [l_20, l_21, q22]
    ])

    # --- 2. Analisis Waktu Tunggu ---
    st.header("1. Analisis Waktu Tunggu (Waiting Time)")
    st.write("Waktu rata-rata yang dihabiskan sebelum berpindah status. Rumus: $1 / \lambda$")
    
    def safe_div(val):
        return 1.0 / val if val != 0 else float('inf')

    wait_data = [
        {"Dari": "Fokus", "Ke": "Distraksi", "Lambda (λ)": l_01, "Waktu Tunggu (Jam)": safe_div(l_01)},
        {"Dari": "Fokus", "Ke": "Rehat",     "Lambda (λ)": l_02, "Waktu Tunggu (Jam)": safe_div(l_02)},
        {"Dari": "Distraksi", "Ke": "Fokus", "Lambda (λ)": l_10, "Waktu Tunggu (Jam)": safe_div(l_10)},
        {"Dari": "Distraksi", "Ke": "Rehat", "Lambda (λ)": l_12, "Waktu Tunggu (Jam)": safe_div(l_12)},
        {"Dari": "Rehat", "Ke": "Fokus",     "Lambda (λ)": l_20, "Waktu Tunggu (Jam)": safe_div(l_20)},
        {"Dari": "Rehat", "Ke": "Distraksi", "Lambda (λ)": l_21, "Waktu Tunggu (Jam)": safe_div(l_21)},
    ]
    st.table(pd.DataFrame(wait_data))

    # --- 3. Matriks Generator ---
    st.subheader("Matriks Generator (Q)")
    st.text(str(Q))

    # --- 4. Tabel Probabilitas ---
    st.header("2. Tabel Probabilitas (Per 30 Menit)")
    
    col1, col2, col3 = st.columns(3)
    time_points_table = np.arange(0, 4.5, 0.5) 

    # Loop untuk menampilkan tabel di 3 kolom berdampingan
    for start_node in range(3):
        start_name = states[start_node]
        initial_vec = np.zeros(3)
        initial_vec[start_node] = 1.0
        
        data_rows = []
        for t in time_points_table:
            P_t = la.expm(Q * t)
            probs = initial_vec.dot(P_t)
            data_rows.append({'Jam': t, 'Fokus': probs[0], 'Distraksi': probs[1], 'Rehat': probs[2]})
        
        df_prob = pd.DataFrame(data_rows)
        
        # Menampilkan di kolom yang sesuai
        with [col1, col2, col3][start_node]:
            st.subheader(f"Mulai: {start_name}")
            st.dataframe(df_prob.style.format("{:.4f}"), hide_index=True)

    # --- 5. Grafik Plot ---
    st.header("3. Grafik Evolusi Probabilitas")
    
    t_values = np.linspace(0, 8, 100)
    P_large = la.expm(Q * 100)
    steady_state = P_large[0]

    fig, axes = plt.subplots(3, 1, figsize=(10, 15), sharex=True)
    colors = ['blue', 'orange', 'green']

    for start_node in range(3):
        ax = axes[start_node]
        probs_over_time = []
        initial_vec = np.zeros(3)
        initial_vec[start_node] = 1.0

        for t in t_values:
            P_t = la.expm(Q * t)
            probs_over_time.append(initial_vec.dot(P_t))
        probs_over_time = np.array(probs_over_time)

        for target_node in range(3):
            ax.plot(t_values, probs_over_time[:, target_node], 
                    label=f'Status: {states[target_node]}', 
                    color=colors[target_node], linewidth=2)
            ax.axhline(y=steady_state[target_node], color=colors[target_node], linestyle='--', alpha=0.5)

        ax.set_title(f'Skenario: Mulai dari {states[start_node]}')
        ax.set_ylabel('Probabilitas')
        ax.grid(True, alpha=0.3)
        if start_node == 0: ax.legend(loc='center right')

    axes[2].set_xlabel('Waktu (Jam)')
    plt.tight_layout()
    
    # Tampilkan Plot di Streamlit
    st.pyplot(fig)

else:
    st.info("Silakan sesuaikan nilai lambda di sidebar kiri, lalu tekan tombol 'Jalankan Simulasi'.")