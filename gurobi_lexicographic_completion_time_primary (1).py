import pandas as pd
import gurobipy as gp
from gurobipy import GRB
problem_id = 2
tight='1.0'
def duplicate_charging_stations(df, ev_df, charging_df, C, *,
                                k_per_station=1,
                                per_station_counts=None,
                                include_original=True,
                                name_fmt="{base}_D{idx}"):
    """
    df[from,to,mode,time,cost], ev_df[from,to,energy_consumed],
    charging_df[station, recharge_rate, charge_capacity] formatlarını bekler.
    """
    if per_station_counts is None:
        per_station_counts = {}

    clones = {}
    for c in C:
        k = int(per_station_counts.get(c, k_per_station))
        clones[c] = [name_fmt.format(base=c, idx=i) for i in range(1, k+1)]

    parts = []
    if include_original:
        parts.append(charging_df.copy())
    for c in C:
        base_row = charging_df[charging_df['station'] == c]
        if base_row.empty:
            raise ValueError(f"charging_df içinde istasyon bulunamadı: {c}")
        for new_name in clones[c]:
            r = base_row.copy()
            r.loc[:, 'station'] = new_name
            parts.append(r)
    charging_df_aug = pd.concat(parts, ignore_index=True)

    df_aug = df.copy()
    for c in C:
        rows_from = df[df['from'] == c]
        if not rows_from.empty:
            for new_name in clones[c]:
                r = rows_from.copy()
                r.loc[:, 'from'] = new_name
                df_aug = pd.concat([df_aug, r], ignore_index=True)

        rows_to = df[df['to'] == c]
        if not rows_to.empty:
            for new_name in clones[c]:
                r = rows_to.copy()
                r.loc[:, 'to'] = new_name
                df_aug = pd.concat([df_aug, r], ignore_index=True)

    ev_aug = ev_df.copy()
    for c in C:
        rows_from = ev_df[ev_df['from'] == c]
        if not rows_from.empty:
            for new_name in clones[c]:
                r = rows_from.copy()
                r.loc[:, 'from'] = new_name
                ev_aug = pd.concat([ev_aug, r], ignore_index=True)

        rows_to = ev_df[ev_df['to'] == c]
        if not rows_to.empty:
            for new_name in clones[c]:
                r = rows_to.copy()
                r.loc[:, 'to'] = new_name
                ev_aug = pd.concat([ev_aug, r], ignore_index=True)

    C_clones = [nm for c in C for nm in clones[c]]
    C_final = (C + C_clones) if include_original else C_clones

    return df_aug.reset_index(drop=True), ev_aug.reset_index(drop=True), charging_df_aug.reset_index(drop=True), C_final

# =========================
# VERİLERİ OKU
# =========================


df          = pd.read_csv(f"mode_{problem_id}_tight.csv")
task_df     = pd.read_csv(f"tasks_{problem_id}_tight_{tight}.csv")
charging_df = pd.read_csv(f"charge_{problem_id}_tight.csv")
ev_df       = pd.read_csv(f"ev_consumption_{problem_id}_tight.csv")

for col in ['from', 'to']:
    df[col]    = df[col].astype(str)
    ev_df[col] = ev_df[col].astype(str)
charging_df['station'] = charging_df['station'].astype(str)

# Fiziksel şarj istasyonlarını klonlama öncesinde sakla.
C_physical = charging_df['station'].tolist()

# Her fiziksel istasyon için toplam kullanılabilir istasyon düğümü sayısı K = |T|.
# Orijinal istasyon zaten ilk kullanım hakkını sağladığı için K-1 klon eklenir.
K = len(task_df)
n_clones = max(0, K - 1)

print("K (istasyon başına toplam kullanım hakkı):", K)
print("Eklenen klon sayısı:", n_clones)

# Aynı fiziksel istasyona ait orijinal ve klonların sıralı listesi.
# Örnek: C1 -> C1_D1 -> C1_D2 -> ...
station_groups = {
    c: [c] + [f"{c}_D{r}" for r in range(1, n_clones + 1)]
    for c in C_physical
}

df_aug, ev_df_aug, charging_df_aug, C_final = duplicate_charging_stations(
    df, ev_df, charging_df, C_physical,
    k_per_station=n_clones,
    include_original=True,
    name_fmt="{base}_D{idx}"
)

df         = df_aug
ev_df      = ev_df_aug
charging_df = charging_df_aug
C          = C_final

# =========================
# KÜME VE PARAMETRE TANIMLARI
# =========================
I_real   = sorted(set(df['from']).union(df['to']))
T        = task_df['task_node'].tolist()
H0       = 'D0'
H1       = 'S0'
S        = df['mode'].unique().tolist()

# Şarj istasyonu ile kendi pickup düğümü arasındaki 0-süreli geçişte kullanılacak yaya modu.
pedestrian_candidates = [s for s in S if str(s).strip().lower() == 'pedestrian']
if not pedestrian_candidates:
    raise ValueError("Mode verisinde 'pedestrian' modu bulunamadı.")
pedestrian_mode = pedestrian_candidates[0]

C_pickup = [f"{c}_PU" for c in C]
I        = sorted(set(I_real) | set(C_pickup) | {H1})
C_all    = C + C_pickup

service_time = {row['task_node']: row['service_time_min'] for _, row in task_df.iterrows()}
service_time.update({node: 0 for node in I if node not in service_time})

tw_start = {row['task_node']: row['time_window_start'] for _, row in task_df.iterrows()}
tw_end   = {row['task_node']: row['time_window_end']   for _, row in task_df.iterrows()}
tw_start.update({node: 0           for node in I if node not in tw_start})
tw_end.update(  {node: float('inf') for node in I if node not in tw_end})

max_battery   = {row['station']: row['charge_capacity'] for _, row in charging_df.iterrows()}
recharge_rate = {row['station']: row['recharge_rate']   for _, row in charging_df.iterrows()}
max_battery.update({node: 0 for node in C_pickup + [H1]})

time     = {(row['from'], row['to'], row['mode']): row['time'] for _, row in df.iterrows()}
cost     = {(row['from'], row['to'], row['mode']): row['cost'] for _, row in df.iterrows()}
energy_ev = {(row['from'], row['to']): row['energy_consumed'] for _, row in ev_df.iterrows()}

# Dummy pickup düğümleri için ark parametreleri
# Pickup düğümü, ilgili şarj istasyonunun ulaşım bağlantılarını devralır.
# Orijinal tabloda bulunmayan mode-node kombinasyonları burada da oluşturulmaz.
for c in C:
    c_pu = f"{c}_PU"

    for j in I:
        for s in S:
            if (c, j, s) in time:
                time[(c_pu, j, s)] = time[(c, j, s)]
                cost[(c_pu, j, s)] = cost[(c, j, s)]
        if (c, j) in energy_ev:
            energy_ev[(c_pu, j)] = energy_ev[(c, j)]

    for i in I:
        for s in S:
            if (i, c, s) in time:
                time[(i, c_pu, s)] = time[(i, c, s)]
                cost[(i, c_pu, s)] = cost[(i, c, s)]
        if (i, c) in energy_ev:
            energy_ev[(i, c_pu)] = energy_ev[(i, c)]

# Operatör isterse EV'yi bıraktıktan sonra aynı fiziksel konumdaki pickup düğümüne
# 0 dakikada yaya olarak geçebilir ve burada EV'nin hazır olmasını bekleyebilir.
for c in C:
    c_pu = f"{c}_PU"
    time[(c, c_pu, pedestrian_mode)] = 0.0
    cost[(c, c_pu, pedestrian_mode)] = 0.0

# b0 değerini CSV'den al
b0 = float(pd.read_csv(f"charge_{problem_id}_tight.csv")["charge_capacity"].iloc[0])

max_travel_time  = max(time.values())  if time  else 0
max_service_time = max(service_time.values()) if service_time else 0

# Zaman kısıtları için Big-M: makaledeki tanım aynen korunur.
M_time = (max_travel_time + max_service_time) * len(I)

# Batarya kısıtları için ayrı Big-M.
# 0 <= b_i <= B0 olduğundan EV tüketim kısıtını kullanılmayan arklarda
# tamamen gevşetmek için B0 + maksimum yay enerji tüketimi yeterlidir.
max_energy_consumption = max(energy_ev.values()) if energy_ev else 0
M_battery = b0 + max_energy_consumption

print("M_time:", M_time)
print("M_battery:", M_battery)

# =========================
# MODEL
# =========================
m = gp.Model("Multimodal_EV_Trip_Planning_with_TW")

# --- Karar Değişkenleri ---
x              = m.addVars(I, I, S, vtype=GRB.BINARY,     name="x")
b              = m.addVars(I, lb=0, ub=b0,                 name="b")
a              = m.addVars(I, lb=0,                        name="a")
d              = m.addVars(I, lb=0,                        name="d")
ell            = m.addVars(C, lb=0.0,                      name="ell")
pickup_wait    = m.addVars(C, lb=0.0,                      name="wait_pickup")
w              = m.addVars(T, lb=0.0,                      name="wait_task")
s_start        = m.addVars(T, lb=0.0,                      name="service_start")
charge_duration = m.addVars(C, lb=0, vtype=GRB.CONTINUOUS, name="charge_duration")

# Veri dosyalarında tanımlı olmayan mode-node kombinasyonları kullanılamaz.
# Self-loop değişkenleri de rota modelinde kullanılmadığından kapatılır.
for i in I:
    for j in I:
        for s in S:
            if i == j or (i, j, s) not in time:
                x[i, j, s].UB = 0
            elif s == 'EV' and (i, j) not in energy_ev:
                # EV ile kullanılabilen bir ark için enerji tüketimi de tanımlı olmalıdır.
                x[i, j, s].UB = 0

# Makaledeki yardımcı ifade: eta_c = istasyondan non-EV modla ayrılan akış.
eta = {
    c: gp.quicksum(
        x[c, j, s]
        for j in I if j != c
        for s in S if s != 'EV'
    )
    for c in C
}

# =========================
# KISITLAR
# =========================

# --- 0. Şarj istasyonu kopyalarının sıralı kullanımı ---
# eta[c] istasyon kopyasının kullanılıp kullanılmadığını gösterir.
# Her kopya en fazla bir kez kullanılabilir.
for c in C:
    m.addConstr(
        eta[c] <= 1,
        name=f"station_copy_at_most_once_{c}"
    )

# Sonraki kopya ancak önceki kopya kullanılmışsa kullanılabilir.
# Böylece C1_D2 kullanılıyorsa C1 ve C1_D1 de kullanılmış olmak zorundadır.
for base, copies in station_groups.items():
    for r in range(len(copies) - 1):
        current_c = copies[r]
        next_c = copies[r + 1]
        m.addConstr(
            eta[next_c] <= eta[current_c],
            name=f"ordered_copy_use_{current_c}_{next_c}"
        )

# --- 1. Başlangıç / Bitiş ---
m.addConstr(gp.quicksum(x[H0, j, 'EV'] for j in I if j not in {H0, H1}) == 1)
m.addConstr(gp.quicksum(x[i, H1, 'EV'] for i in I if i not in {H0, H1}) == 1)

for j in I:
    for s in S:
        if s != 'EV':
            m.addConstr(x[H0, j, s] == 0)
        m.addConstr(x[H1, j, s] == 0)   # H1'den çıkış yok

for i in I:
    for s in S:
        if s != 'EV':
            m.addConstr(x[i, H1, s] == 0)
        m.addConstr(x[i, H0, s] == 0)   # H0'a giriş yok

# --- 2. Görev Ziyaret Kısıtları ---
for t in T:
    m.addConstr(gp.quicksum(x[i, t, s] for i in I if i != t for s in S) == 1)
    m.addConstr(gp.quicksum(x[t, j, s] for j in I if j != t for s in S) == 1)

# --- 3. Şarjla ilgili düğümler arasındaki doğrudan geçişler ---
# Genel olarak charging-related -> charging-related geçişler yasaktır.
# Tek istisna: bir şarj istasyonundan kendi pickup düğümüne 0-süreli pedestrian geçişi.
for i in C_all:
    for j in C_all:
        if i != j:
            for s in S:
                is_own_pickup_walk = (
                    i in C
                    and j == f"{i}_PU"
                    and s == pedestrian_mode
                )
                if not is_own_pickup_walk:
                    m.addConstr(x[i, j, s] == 0, name=f"no_charge_to_charge_{i}_{j}_{s}")

# --- 4. Şarj Moduna Giriş/Çıkış Kuralları ---

# Kural 1: C_pickup'a EV ile varış yasak
for c_pu in C_pickup:
    m.addConstr(
        gp.quicksum(x[i, c_pu, 'EV'] for i in I if i != c_pu) == 0,
        name=f"no_ev_arrival_at_pickup_{c_pu}"
    )

# Kural 2: C'den EV ile çıkış yasak
for c in C:
    m.addConstr(
        gp.quicksum(x[c, j, 'EV'] for j in I if j != c) == 0,
        name=f"no_ev_departure_from_dropoff_{c}"
    )

# Kural 3: C_pickup'tan sadece EV ile çıkış
for c_pu in C_pickup:
    for s in S:
        if s != 'EV':
            m.addConstr(
                gp.quicksum(x[c_pu, j, s] for j in I if j != c_pu) == 0,
                name=f"only_ev_departure_from_pickup_{c_pu}_{s}"
            )

# Kural 4: C'ye sadece EV ile giriş
for c in C:
    for i in I:
        if i == c: continue
        for s in S:
            if s != 'EV':
                m.addConstr(x[i, c, s] == 0, name=f"no_nonEV_entry_to_drop_{c}_{i}_{s}")

# --- 5. Akış Korunumu (H0, H1 hariç) ---
for i in I:
    if i not in {H0, H1}:
        m.addConstr(
            gp.quicksum(x[k, i, s] for k in I if k != i for s in S)
            == gp.quicksum(x[i, j, s] for j in I if j != i for s in S),
            name=f"flow_conservation_{i}"
        )

# --- 6. EV Sürekliliği (Görev Düğümleri) ---
for i in T:
    m.addConstr(
        gp.quicksum(x[j, i, 'EV'] for j in I if j != i)
        == gp.quicksum(x[i, k, 'EV'] for k in I if k != i),
        name=f"ev_continuity_{i}"
    )

# --- 7. Zaman Kısıtları ---

m.addConstr(a[H0] == 0, name="arrival_at_H0")
m.addConstr(d[H0] == 0, name="departure_from_H0")

for t in T:
    # s_start[t] >= a[t] ayrıca yazılmıyor; w[t] = s_start[t] - a[t] ve w[t] >= 0
    # aynı koşulu zaten sağlar.
    m.addConstr(s_start[t] >= tw_start[t], name=f"tw_start_{t}")
    m.addConstr(s_start[t] <= tw_end[t],   name=f"tw_end_hard_{t}")
    m.addConstr(w[t] == s_start[t] - a[t], name=f"wait_definition_{t}")


# Şarj istasyonu ile ilgili pickup düğümünün birlikte kullanılması
for c in C:
    c_pu = f"{c}_PU"
    arrivals_to_pu   = gp.quicksum(x[i, c_pu, s] for i in I if i != c_pu for s in S)
    arrivals_to_drop = gp.quicksum(x[i, c,    s] for i in I if i != c     for s in S)
    m.addConstr(arrivals_to_pu == arrivals_to_drop,
                name=f"pickup_requires_drop_at_{c}")

# Ayrılış zamanı hesaplamaları
for i in I:
    if i in T:
        m.addConstr(d[i] == s_start[i] + service_time[i], name=f"departure_task_{i}")

    elif i in C:
        # EV bırakıldıktan sonra operatör non-EV modla hemen ayrılır: d_c = a_c.
        m.addConstr(d[i] <= a[i] + M_time * (1 - eta[i]), name=f"dep_charge_nonev_upper_{i}")
        m.addConstr(d[i] >= a[i] - M_time * (1 - eta[i]), name=f"dep_charge_nonev_lower_{i}")

    elif i in C_pickup:
        # Operatör pickup düğümüne şarj tamamlanmadan önce gelebilir.
        # Bu durumda pickup_wait kadar bekledikten sonra EV ile ayrılır.
        c = i[:-3]  # "_PU" son ekini kaldır.
        m.addConstr(d[i] == a[i] + pickup_wait[c], name=f"departure_dummy_{i}")

# Yay bazlı zaman akışı: yalnızca travel-time tablosunda tanımlı arklar.
for (i, j, s), travel_time in time.items():
    if i == j or i not in I or j not in I or s not in S:
        continue
    m.addConstr(a[j] >= d[i] + travel_time - M_time * (1 - x[i, j, s]),
                name=f"time_flow_lower_{i}_{j}_{s}")
    m.addConstr(a[j] <= d[i] + travel_time + M_time * (1 - x[i, j, s]),
                name=f"time_flow_upper_{i}_{j}_{s}")

# EV'nin pickup'tan ayrılma zamanı: d[c_pu] = a[c] + Delta_c + ell_c.
# Böylece operatör pickup'a şarj tamamlanmadan önce gelebilir; gerekirse pickup_wait kadar bekler.
# ell[c], şarj tamamlandıktan sonra EV'nin pickup'tan ayrılmasına kadar geçen süreyi gösterir.
for c in C:
    c_pu = f"{c}_PU"
    m.addConstr(
        d[c_pu] <= a[c] + charge_duration[c] + ell[c] + M_time * (1 - eta[c]),
        name=f"charge_total_duration_upper_{c}"
    )
    m.addConstr(
        d[c_pu] >= a[c] + charge_duration[c] + ell[c] - M_time * (1 - eta[c]),
        name=f"charge_total_duration_lower_{c}"
    )

# Aynı fiziksel istasyona ait kullanılan kopyalar zaman bakımından da sıralıdır.
# Bir sonraki kopya kullanılıyorsa, önceki kopyanın pickup düğümünden EV ile ayrıldıktan sonra ziyaret edilebilir.
for base, copies in station_groups.items():
    for r in range(len(copies) - 1):
        current_c = copies[r]
        next_c = copies[r + 1]
        current_pu = f"{current_c}_PU"
        m.addConstr(
            a[next_c] >= d[current_pu] - M_time * (1 - eta[next_c]),
            name=f"temporal_copy_order_{current_c}_{next_c}"
        )

# =========================
# BATARYA KISITLARI
# =========================

# 1. Başlangıç batarya seviyesi
m.addConstr(b[H0] == b0, name="initial_battery")

# 2. Batarya Tüketimi (EV modunda, gerçek ark olan çiftler için)
for (i, j), energy_val in energy_ev.items():
    if i == j: continue
    m.addConstr(b[j] <= b[i] - energy_val + M_battery * (1 - x[i, j, 'EV']),
                name=f"battery_consumption_upper_{i}_{j}")
    m.addConstr(b[j] >= b[i] - energy_val - M_battery * (1 - x[i, j, 'EV']),
                name=f"battery_consumption_lower_{i}_{j}")

# 3. EV Dışı Modlarda Batarya Koruma
# Makaledeki kısıt, tanımlı bütün non-EV arklarına uygulanır; pickup'a girişler hariçtir.
for (i, j, s), _travel_time in time.items():
    if i == j or j in C_pickup or s == 'EV':
        continue
    if i not in I or j not in I or s not in S:
        continue
    m.addConstr(b[j] <= b[i] + M_battery * (1 - x[i, j, s]),
                name=f"battery_sustain_upper_{i}_{j}_{s}")
    m.addConstr(b[j] >= b[i] - M_battery * (1 - x[i, j, s]),
                name=f"battery_sustain_lower_{i}_{j}_{s}")

# 4. Şarj Sonrası Batarya Seviyesi (b[c_pu])
# max_charge_duration ve battery_max_cap / battery_continuity kısıtları kaldırıldı;
# bunlar bat_recharge, 0 <= b_i <= B0 ve Delta_c >= 0 ile redundanttır.
for c in C:
    c_pu = f"{c}_PU"
    rate = recharge_rate[c]

    m.addConstr(
        b[c_pu] <= b[c] + rate * charge_duration[c] + M_battery * (1 - eta[c]),
        name=f"battery_recharge_upper_{c}"
    )
    m.addConstr(
        b[c_pu] >= b[c] + rate * charge_duration[c] - M_battery * (1 - eta[c]),
        name=f"battery_recharge_lower_{c}"
    )
# 5. Şarj istasyonu kullanımını pozitif batarya artışına bağlama
# Eğer b[c_pu] - b[c] = 0 ise, c istasyonuna EV ile giriş yapılamaz.
# Böylece charging station şarj yapılmadan transit düğüm olarak kullanılamaz.

M_charge_link = 1000.0

for c in C:
    c_pu = f"{c}_PU"

    ev_arrival_to_c = gp.quicksum(
        x[i, c, 'EV']
        for i in I
        if i != c
    )

    m.addConstr(
        ev_arrival_to_c
        <= M_charge_link * (b[c_pu] - b[c]),
        name=f"positive_charge_if_station_used_{c}"
    )
# =========================
# LEXICOGRAPHIC AMAÇ FONKSİYONLARI
# Priority 1: end depot arrival / trip completion time
# Priority 2: total trip cost = arc costs + post-charging EV idle cost
# =========================
q_idle = 1.0  # normalized cost unit per minute; baseline value

arc_cost_total = gp.quicksum(
    arc_cost * x[i, j, s]
    for (i, j, s), arc_cost in cost.items()
    if i in I and j in I and s in S and i != j
)

post_charge_idle_cost = q_idle * gp.quicksum(ell[c] for c in C)
total_trip_cost = arc_cost_total + post_charge_idle_cost

# Strict lexicographic optimization: larger priority is optimized first.
m.ModelSense = GRB.MINIMIZE
m.setObjectiveN(
    a[H1],
    index=0,
    priority=2,
    weight=1.0,
    abstol=0.0,
    reltol=0.0,
    name="trip_completion_time"
)
m.setObjectiveN(
    total_trip_cost,
    index=1,
    priority=1,
    weight=1.0,
    abstol=0.0,
    reltol=0.0,
    name="total_trip_cost"
)


# =========================
# ÇÖZÜCÜ PARAMETRELERİ
# =========================
m.Params.OutputFlag      = 1
m.Params.LogFile         = "run.log"
m.Params.DisplayInterval = 60
m.Params.TimeLimit       = 1 * 60 * 60
m.Params.MIPGap          = 0
m.Params.MIPFocus        = 0
m.Params.Heuristics      = 1
m.Params.Cuts            = 1
m.Params.Presolve        = 1
m.Params.IntegralityFocus = 1

m.optimize()
m.write("incumbent.sol")

# =========================
# ÇÖZÜM ÇIKTISI
# =========================
log_lines = []

def log(msg):
    print(msg)
    log_lines.append(msg)

st = m.Status
log(f"Status: {st}  Runtime: {m.Runtime:.1f}s  SolCount: {m.SolCount}")

if m.SolCount > 0:
    arc_cost_value = sum(
        cost.get((i, j, s), 0.0) * var.X
        for (i, j, s), var in x.items()
        if var.X > 0.5
    )
    idle_cost_value = q_idle * sum(ell[c].X for c in C)
    total_trip_cost_value = arc_cost_value + idle_cost_value
    log(f"Primary objective - End depot arrival a[H1]: {a[H1].X:,.6f}")
    log(f"Secondary objective - Arc cost: {arc_cost_value:,.6f}")
    log(f"Secondary objective - Post-charge idle cost: {idle_cost_value:,.6f}")
    log(f"Secondary objective - Total trip cost: {total_trip_cost_value:,.6f}")

    if st == GRB.TIME_LIMIT:
        log("⏳ Zaman sınırında durdu; eldeki en iyi çözümü yazdırıyorum…")
    elif st == GRB.SUBOPTIMAL:
        log("ℹ️ Suboptimal çözüm.")
    elif st == GRB.INTERRUPTED:
        log("⏸️ Kesildi; eldeki çözümü yazdırıyorum…")

    log("\n--- ROTA BİLGİLERİ ---")
    total_cost = 0
    used_nodes = {H0, H1}

    for (i, j, s), var in x.items():
        if var.X > 0.5:
            cij = cost.get((i, j, s), 0)
            total_cost += cij
            log(f"  {i:>6} → {j:<6}  ({s:<10})  Cost: {cij:.2f}")
            used_nodes.add(i); used_nodes.add(j)

    log(f"\nToplam Ark Maliyeti: {total_cost:.2f}")
    log(f"Post-charge Idle Maliyeti (q={q_idle:g}): {idle_cost_value:.2f}")
    log(f"Toplam Trip Maliyeti: {total_trip_cost_value:.2f}")

    log("\n--- BATARYA SEVİYELERİ ---")
    for i in sorted(list(used_nodes)):
        log(f"  {i:>10}: {b[i].X:6.2f} %")

    log("\n--- ZAMAN BİLGİLERİ (dakika) ---")
    header = f"{'Düğüm':>10} | {'Varış (a)':>12} | {'Başlama (s_start)':>18} | {'Ayrılma (d)':>12}"
    log(header)
    log("-" * (len(header) + 2))
    for i in sorted(list(used_nodes)):
        arrival_str    = f"{a[i].X:12.1f}"
        departure_str  = f"{d[i].X:12.1f}"
        start_str      = f"{s_start[i].X:18.1f}" if i in T else f"{'---':>18}"
        log(f"{i:>10} | {arrival_str} | {start_str} | {departure_str}")

    log("\n--- BEKLEME SÜRELERİ (dakika) ---")
    log("Şarj Beklemeleri (ell):")
    any_charge_wait = False
    for c in C:
        is_used_val = sum(x[i, c, s].X for i in I if i != c for s in S)
        if is_used_val > 0.5 and ell[c].X > 1e-6:
            any_charge_wait = True
            log(f"  {c:>10}: {ell[c].X:6.2f}")
    if not any_charge_wait:
        log("  (Şarj sonrası EV beklemesi yok)")

    log("\nPickup'ta Operatör Beklemeleri (pickup_wait):")
    any_pickup_wait = False
    for c in C:
        is_used_val = sum(x[i, c, s].X for i in I if i != c for s in S)
        if is_used_val > 0.5 and pickup_wait[c].X > 1e-6:
            any_pickup_wait = True
            log(f"  {c:>10}: {pickup_wait[c].X:6.2f}")
    if not any_pickup_wait:
        log("  (Pickup'ta operatör beklemesi yok)")

    log("\nGörev Beklemeleri (w):")
    any_task_wait = False
    for i in T:
        if i in used_nodes and w[i].X > 1e-6:
            any_task_wait = True
            log(f"  {i:>10}: {w[i].X:6.2f}")
    if not any_task_wait:
        log("  (Görev beklemesi yok)")

    log("\nGerçek Şarj Süreleri (charge_duration, dk):")
    any_charge_time = False
    for c in C:
        is_used_val = sum(x[i, c, s].X for i in I if i != c for s in S)
        if is_used_val > 0.5 and charge_duration[c].X > 1e-6:
            any_charge_time = True
            log(f"  {c:>10}: {charge_duration[c].X:6.2f}")
    if not any_charge_time:
        log("  (Gerçek şarj yapılmadı)")

elif st == GRB.INFEASIBLE:
    log("\n❌ Model infeasible, IIS hesaplanıyor…")
    m.computeIIS()
    m.write("model_iis.ilp")
else:
    log(f"\nℹ️ Model statüsü: {st}, çözüm bulunamadı.")

output_file = f"time_lexicographic_{problem_id}_{tight}.txt"
with open(output_file, "w", encoding="utf-8") as f:
    for line in log_lines:
        f.write(line + "\n")

print(f"\n📄 Çözüm çıktısı '{output_file}' dosyasına kaydedildi.")

