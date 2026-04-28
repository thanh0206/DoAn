import streamlit as st
import cv2
import numpy as np
import face_recognition
import face_recognition_models
import os
import pickle
import sqlite3
import pandas as pd
from datetime import datetime, time, timedelta

# Định tuyến mô hình nhận diện khuôn mặt
os.environ["FACE_RECOGNITION_MODELS"] = os.path.dirname(face_recognition_models.__file__)

# ==========================================
# CẤU HÌNH TRANG WEB CHÍNH
# ==========================================
st.set_page_config(page_title="Hệ Thống Điểm Danh HRMS", page_icon="🏢", layout="wide")
st.title("HỆ THỐNG QUẢN LÝ NHÂN SỰ BẰNG AI")

# Tiêm CSS đặc trị lật camera
st.markdown(
    """
    <style>
    [data-testid="stCameraInput"] video,
    [data-testid="stCameraInput"] canvas {
        transform: scaleX(1) !important;
        -webkit-transform: scaleX(1) !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ==========================================
# CÁC HÀM XỬ LÝ DATABASE
# ==========================================
def init_db():
    conn = sqlite3.connect('attendance.db')
    cursor = conn.cursor()
    
    cursor.execute('''CREATE TABLE IF NOT EXISTS cham_cong 
                      (id INTEGER PRIMARY KEY AUTOINCREMENT, 
                       ten TEXT NOT NULL, 
                       ngay TEXT NOT NULL, 
                       gio_in TEXT, 
                       gio_out TEXT, 
                       di_tre_phut INTEGER)''')
    
    try:
        cursor.execute("SELECT ngay_ap_dung FROM cai_dat LIMIT 1")
    except sqlite3.OperationalError:
        cursor.execute("DROP TABLE IF EXISTS cai_dat")
        
    cursor.execute('''CREATE TABLE IF NOT EXISTS cai_dat
                      (id INTEGER PRIMARY KEY AUTOINCREMENT,
                       gio_in_chuan TEXT,
                       gio_out_chuan TEXT,
                       ngay_ap_dung TEXT)''')
    
    cursor.execute("SELECT COUNT(*) FROM cai_dat")
    if cursor.fetchone()[0] == 0:
        cursor.execute("INSERT INTO cai_dat (gio_in_chuan, gio_out_chuan, ngay_ap_dung) VALUES ('07:30', '16:30', '2000-01-01')")
        
    conn.commit()
    conn.close()

def get_system_settings():
    now_str = datetime.now().strftime("%Y-%m-%d")
    conn = sqlite3.connect('attendance.db')
    cursor = conn.cursor()
    
    cursor.execute("SELECT gio_in_chuan, gio_out_chuan FROM cai_dat WHERE ngay_ap_dung <= ? ORDER BY ngay_ap_dung DESC LIMIT 1", (now_str,))
    res = cursor.fetchone()
    conn.close()
    
    if res is None:
        return '07:30', '16:30'
    return res[0], res[1]

def mark_attendance_db(name):
    if name == "Unknown":
        return None

    now = datetime.now()
    date_today = now.strftime("%Y-%m-%d")
    time_now_str = now.strftime("%H:%M:%S")

    gio_in_str, gio_out_str = get_system_settings()
    h_in, m_in = map(int, gio_in_str.split(':'))
    h_out, m_out = map(int, gio_out_str.split(':'))
    
    time_chuan_in = now.replace(hour=h_in, minute=m_in, second=0, microsecond=0)
    time_chuan_out = now.replace(hour=h_out, minute=m_out, second=0, microsecond=0)

    conn = sqlite3.connect('attendance.db')
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM cham_cong WHERE ten=? AND ngay=?", (name, date_today))
    record = cursor.fetchone()
    status_msg = None

    if not record:
        if now < time_chuan_out:
            late_minutes = 0
            if now > time_chuan_in:
                late_minutes = int((now - time_chuan_in).total_seconds() / 60)

            cursor.execute(
                "INSERT INTO cham_cong (ten, ngay, gio_in, di_tre_phut) VALUES (?, ?, ?, ?)",
                (name, date_today, time_now_str, late_minutes)
            )

            status_msg = f"🟢 IN: {time_now_str}"
            if late_minutes > 0:
                status_msg += f" (Trễ {late_minutes}p)"
        else:
            cursor.execute(
                "INSERT INTO cham_cong (ten, ngay, gio_out, di_tre_phut) VALUES (?, ?, ?, ?)",
                (name, date_today, time_now_str, 0)
            )
            status_msg = f"🔴 OUT: {time_now_str} (Thiếu IN)"
    else:
        gio_out_hien_tai = record[4]
        if now >= time_chuan_out:
            if gio_out_hien_tai is None:
                cursor.execute(
                    "UPDATE cham_cong SET gio_out=? WHERE ten=? AND ngay=?",
                    (time_now_str, name, date_today)
                )
                status_msg = f"🔴 OUT: {time_now_str}"
            else:
                status_msg = "SPAM_BLOCK"
        else:
            status_msg = "SPAM_BLOCK"

    conn.commit()
    conn.close()
    return status_msg

init_db()

# ==========================================
# HÀM TẢI DỮ LIỆU KHUÔN MẶT
# ==========================================
@st.cache_resource 
def load_known_faces():
    cache_file = "face_encodings_cache.pkl"
    if os.path.exists(cache_file):
        with open(cache_file, 'rb') as f:
            cache_data = pickle.load(f)
            return cache_data["encodings"], cache_data["names"]
    return [], []

known_faces_encodings, known_faces_names = load_known_faces()

# ==========================================
# TẠO MENU ĐIỀU HƯỚNG BÊN TRÁI (SIDEBAR)
# ==========================================
st.sidebar.title("📌 Menu Chức Năng")
menu_choice = st.sidebar.radio("Chọn chức năng:", [
    "📸 Khởi động Camera Điểm Danh", 
    "🧑‍💼 Quản Lý Đăng Ký", # <--- Đã Đổi Tên
    "📊 Xem Lịch Sử Điểm Danh",
    "⚙️ Cài Đặt Hệ Thống"
])

# Bảo vệ phần cứng
if menu_choice != "📸 Khởi động Camera Điểm Danh":
    if "run_camera" in st.session_state:
        st.session_state.run_camera = False
    if "camera" in st.session_state and st.session_state.camera is not None:
        st.session_state.camera.release()
        st.session_state.camera = None

# ==========================================
# CHỨC NĂNG 1: CAMERA ĐIỂM DANH
# ==========================================
if menu_choice == "📸 Khởi động Camera Điểm Danh":
    st.header("🎥 Khu vực Quét Khuôn Mặt")

    if len(known_faces_encodings) == 0:
        st.error("⚠️ Chưa có dữ liệu khuôn mặt")
    else:
        st.success(f"✅ Đã nạp {len(known_faces_encodings)} người")

        if "run_camera" not in st.session_state:
            st.session_state.run_camera = False
        if "camera" not in st.session_state:
            st.session_state.camera = None
        if "last_time_seen" not in st.session_state:
            st.session_state.last_time_seen = {}
        if "log" not in st.session_state:
            st.session_state.log = []

        col1, col2 = st.columns(2)
        with col1:
            if st.button("▶️ Bật Camera"):
                if st.session_state.camera is None:
                    st.session_state.camera = cv2.VideoCapture(0)
                st.session_state.run_camera = True
        with col2:
            if st.button("⏹️ Tắt Camera"):
                st.session_state.run_camera = False
                if st.session_state.camera:
                    st.session_state.camera.release()
                    st.session_state.camera = None

        status_box = st.empty()
        FRAME_WINDOW = st.empty()
        log_container = st.empty()

        if st.session_state.run_camera and st.session_state.camera:
            cap = st.session_state.camera

            while st.session_state.run_camera:
                ret, frame = cap.read()
                if not ret:
                    st.warning("⚠️ Không đọc được camera")
                    break

                frame = cv2.flip(frame, 1)
                small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
                rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

                face_locations = face_recognition.face_locations(rgb_small)
                face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

                if len(face_encodings) > 1:
                    status_box.warning("⚠️ Chỉ quét 1 người")
                else:
                    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
                        name = "Unknown"

                        if len(known_faces_encodings) > 0:
                            distances = face_recognition.face_distance(known_faces_encodings, face_encoding)
                            best_idx = np.argmin(distances)

                            if distances[best_idx] < 0.45:
                                real_name = known_faces_names[best_idx]
                                name = real_name

                                now_ts = datetime.now().timestamp()
                                last_ts = st.session_state.last_time_seen.get(real_name, 0)

                                if now_ts - last_ts > 3:
                                    msg = mark_attendance_db(real_name)
                                    st.session_state.last_time_seen[real_name] = now_ts

                                    if msg and msg != "SPAM_BLOCK":
                                        st.session_state.log.insert(0, f"{real_name} - {msg}")
                                        st.session_state.log = st.session_state.log[:5]

                                        color = "#02b32f" if "IN" in msg else "#d90429"
                                        status_box.markdown(
                                            f"<div style='padding:10px;border-radius:10px;background:{color};color:white;font-weight:bold'>{real_name}: {msg}</div>",
                                            unsafe_allow_html=True
                                        )

                        top *= 4; right *= 4; bottom *= 4; left *= 4
                        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                        cv2.putText(frame, name, (left, top-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

                FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

                if st.session_state.log:
                    log_html = "### 🧾 Hoạt động gần đây<br>"
                    for log in st.session_state.log:
                        log_html += f"• {log}<br>"
                    log_container.markdown(log_html, unsafe_allow_html=True)

                import time
                time.sleep(0.03)

# ==========================================
# CHỨC NĂNG 2: QUẢN LÝ ĐĂNG KÝ (MỚI)
# ==========================================
elif menu_choice == "🧑‍💼 Quản Lý Đăng Ký":
    st.header("🧑‍💼 Quản Lý Hồ Sơ Khuôn Mặt")
    
    # Chia làm 3 Tab chuyên biệt
    tab_reg, tab_del, tab_gallery = st.tabs(["➕ Đăng Ký Mới", "🗑️ Xóa Khuôn Mặt", "🖼️ Kho Ảnh Đăng Ký"])

    # ------------------------------------------
    # TAB 1: ĐĂNG KÝ GƯƠNG MẶT MỚI
    # ------------------------------------------
    with tab_reg:
        st.subheader("Đăng Ký Thành Viên Mới")
        st.info("Nhập tên, sau đó nhìn thẳng vào Camera và bấm nút 'Take Photo'.")

        new_name = st.text_input("Nhập Tên người mới (Viết liền không dấu, VD: TuanAnh):")

        if new_name:
            picture = st.camera_input("📸 Camera Đăng Ký")

            if picture:
                bytes_data = picture.getvalue()
                cv2_img = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)
                rgb_img = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)

                with st.spinner('Đang phân tích khuôn mặt...'):
                    encodings = face_recognition.face_encodings(rgb_img)

                if len(encodings) > 0:
                    if not os.path.exists("datasheet"): 
                        os.makedirs("datasheet")
                    
                    count = len([f for f in os.listdir("datasheet") if f.startswith(new_name)]) + 1
                    filename = f"datasheet/{new_name}_{count}.jpg"
                    cv2.imwrite(filename, cv2_img)

                    # Cập nhật Cache hiện tại
                    known_faces_encodings.append(encodings[0])
                    known_faces_names.append(new_name)
                    
                    # Lưu vào file PKL
                    with open("face_encodings_cache.pkl", 'wb') as f:
                        pickle.dump({"encodings": known_faces_encodings, "names": known_faces_names}, f)

                    st.cache_resource.clear()
                    st.success(f"🎉 Đã đăng ký thành công khuôn mặt cho: {new_name}!")
                    st.balloons()
                else:
                    st.error("⚠️ Không tìm thấy rõ khuôn mặt. Vui lòng thử lại!")

    # ------------------------------------------
    # TAB 2: XÓA GƯƠNG MẶT
    # ------------------------------------------
    with tab_del:
        st.subheader("🗑️ Xóa dữ liệu nhân viên nghỉ việc")
        
        if len(known_faces_names) == 0:
            st.warning("⚠️ Hệ thống hiện chưa có dữ liệu khuôn mặt nào.")
        else:
            unique_users = sorted(list(set(known_faces_names)))
            user_to_delete = st.selectbox("👤 Chọn nhân viên cần xóa:", ["-- Vui lòng chọn --"] + unique_users)

            if user_to_delete != "-- Vui lòng chọn --":
                st.error(f"⚠️ **CẢNH BÁO:** Thao tác này sẽ xóa vĩnh viễn dữ liệu nhận diện và kho ảnh của **{user_to_delete}**. (Lịch sử điểm danh vẫn sẽ được giữ lại trong hệ thống).")
                
                if st.button("🗑️ Xác nhận Xóa", type="primary"):
                    # 1. Tải lại dữ liệu gốc từ file để đảm bảo an toàn
                    with open("face_encodings_cache.pkl", 'rb') as f:
                        cache_data = pickle.load(f)
                        encodings = cache_data["encodings"]
                        names = cache_data["names"]

                    # 2. Lọc bỏ người bị xóa ra khỏi mảng dữ liệu
                    new_encodings = [enc for enc, name in zip(encodings, names) if name != user_to_delete]
                    new_names = [name for name in names if name != user_to_delete]

                    # 3. Ghi đè lại file PKL
                    with open("face_encodings_cache.pkl", 'wb') as f:
                        pickle.dump({"encodings": new_encodings, "names": new_names}, f)

                    st.cache_resource.clear()

                    # 4. Xóa toàn bộ ảnh của người đó trong thư mục datasheet
                    if os.path.exists("datasheet"):
                        for file in os.listdir("datasheet"):
                            if file.startswith(user_to_delete + "_"):
                                try:
                                    os.remove(os.path.join("datasheet", file))
                                except:
                                    pass

                    st.success(f"✅ Đã xóa thành công hồ sơ khuôn mặt của {user_to_delete}!")
                    import time
                    time.sleep(1.5)
                    st.rerun() # Tải lại trang để cập nhật danh sách

    # ------------------------------------------
    # TAB 3: KHO ẢNH (ĐƯỢC CHUYỂN QUA ĐÂY)
    # ------------------------------------------
    with tab_gallery:
        st.subheader("🖼️ Truy xuất hình ảnh đăng ký")
        if not os.path.exists("datasheet") or len(os.listdir("datasheet")) == 0:
            st.warning("⚠️ Thư mục ảnh trống. Chưa có ai đăng ký vào hệ thống!")
        else:
            all_files = os.listdir("datasheet")
            # Lọc ra những file ảnh hợp lệ
            unique_names = list(set([f.split('_')[0] for f in all_files if f.endswith(('.jpg', '.png', '.jpeg'))]))
            
            if unique_names:
                selected_name = st.selectbox("👤 Chọn nhân viên để xem ảnh:", ["-- Vui lòng chọn tên --"] + sorted(unique_names))
                if selected_name != "-- Vui lòng chọn tên --":
                    user_images = [f for f in all_files if f.startswith(selected_name + "_")]
                    st.info(f"📸 Tìm thấy **{len(user_images)}** ảnh gốc của **{selected_name}**")
                    
                    cols = st.columns(3)
                    for index, img_name in enumerate(user_images):
                        img_path = os.path.join("datasheet", img_name)
                        cols[index % 3].image(img_path, caption=img_name, use_container_width=True)
            else:
                st.warning("Không tìm thấy định dạng ảnh hợp lệ.")

# ==========================================
# CHỨC NĂNG 3: XEM LỊCH SỬ ĐIỂM DANH (ĐÃ GỌN LẠI)
# ==========================================
elif menu_choice == "📊 Xem Lịch Sử Điểm Danh":
    st.header("Báo Cáo & Dữ Liệu Hệ Thống")
    
    view_mode = st.radio("⚙️ Chọn chế độ truy xuất:", 
                         ["📅 Thống kê theo Ngày", "👤 Lịch sử theo Nhân Viên"], 
                         horizontal=True)
    st.divider()

    # ------------------------------------------
    # XEM THEO NGÀY
    # ------------------------------------------
    if view_mode == "📅 Thống kê theo Ngày":
        st.subheader("🔍 Truy xuất dữ liệu theo ngày")
        selected_date = st.date_input("Chọn ngày muốn kiểm tra:", datetime.now())
        date_str = selected_date.strftime("%Y-%m-%d")

        conn = sqlite3.connect('attendance.db')
        query = "SELECT ten AS 'Họ và Tên', gio_in AS 'Giờ IN', gio_out AS 'Giờ OUT', di_tre_phut AS 'Đi Trễ (Phút)' FROM cham_cong WHERE ngay = ?"
        df_raw = pd.read_sql_query(query, conn, params=(date_str,))
        conn.close()

        if os.path.exists("datasheet"):
            all_files = os.listdir("datasheet")
            registered_users = set([f.split('_')[0] for f in all_files if f.endswith(('.jpg', '.png', '.jpeg'))])
        else:
            registered_users = set()

        if not df_raw.empty:
            df_valid = df_raw[df_raw['Giờ IN'].notna()].copy()
            present_users = set(df_valid['Họ và Tên'].tolist())
        else:
            df_valid = pd.DataFrame()
            present_users = set()

        df_display = df_raw.fillna("---")
        df_valid = df_valid.fillna("---")

        col_present, col_absent = st.columns(2)

        with col_present:
            st.markdown(f"### ✅ Có mặt hợp lệ ({len(df_valid)})")
            if not df_valid.empty:
                st.dataframe(df_valid, use_container_width=True)
            else:
                st.info("Chưa có ai check-in hợp lệ vào buổi sáng.")

        with col_absent:
            absent_users = sorted(list(registered_users - present_users))
            st.markdown(f"### ❌ Vắng mặt / Vi phạm ({len(absent_users)})")
            if absent_users:
                df_absent = pd.DataFrame(absent_users, columns=["Họ và Tên"])
                st.table(df_absent) 
            else:
                if registered_users:
                    st.success("Tuyệt vời! Hôm nay đi làm đầy đủ.")
                else:
                    st.warning("Hệ thống chưa có người dùng.")

        st.divider()
        st.markdown(f"### 🕒 Toàn bộ nhật ký quét camera ({len(df_display)})")
        if not df_display.empty:
            st.dataframe(df_display, use_container_width=True)
        else:
            st.write("Không có lượt quét camera nào trong ngày.")

        # XUẤT EXCEL
        if not df_display.empty or absent_users:
            st.subheader(f"📥 Xuất báo cáo ngày {date_str}")
            import io
            from openpyxl.styles import Font, Alignment, PatternFill, Border, Side

            buffer = io.BytesIO()
            with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                header_font = Font(color="FFFFFF", bold=True, size=12)
                center_alignment = Alignment(horizontal='center', vertical='center')
                thin_border = Border(left=Side(style='thin'), right=Side(style='thin'), top=Side(style='thin'), bottom=Side(style='thin'))

                if not df_display.empty:
                    df_display.to_excel(writer, index=False, sheet_name='Nhat_Ky_Quet_Mat')
                    ws_present = writer.sheets['Nhat_Ky_Quet_Mat']
                    header_fill_blue = PatternFill(start_color="4F81BD", end_color="4F81BD", fill_type="solid")
                    
                    for cell in ws_present[1]:
                        cell.fill = header_fill_blue
                        cell.font = header_font
                        cell.alignment = center_alignment
                        cell.border = thin_border
                    for col in ws_present.columns:
                        max_length = 0
                        column_letter = col[0].column_letter
                        for cell in col:
                            cell.border = thin_border
                            cell.alignment = center_alignment
                            try:
                                if len(str(cell.value)) > max_length: max_length = len(str(cell.value))
                            except: pass
                        ws_present.column_dimensions[column_letter].width = max_length + 5

                if absent_users:
                    df_absent_excel = pd.DataFrame(absent_users, columns=["Họ và Tên"])
                    df_absent_excel.to_excel(writer, index=False, sheet_name='Danh_Sach_Vang')
                    ws_absent = writer.sheets['Danh_Sach_Vang']
                    header_fill_red = PatternFill(start_color="C0504D", end_color="C0504D", fill_type="solid")
                    
                    for cell in ws_absent[1]:
                        cell.fill = header_fill_red
                        cell.font = header_font
                        cell.alignment = center_alignment
                        cell.border = thin_border
                    for col in ws_absent.columns:
                        max_length = 0
                        column_letter = col[0].column_letter
                        for cell in col:
                            cell.border = thin_border
                            cell.alignment = center_alignment
                            try:
                                if len(str(cell.value)) > max_length: max_length = len(str(cell.value))
                            except: pass
                        ws_absent.column_dimensions[column_letter].width = max_length + 5

            st.download_button(
                label=f"📄 Tải về Báo Cáo Ngày {date_str}",
                data=buffer.getvalue(),
                file_name=f"Bao_cao_HRMS_{date_str.replace('-', '')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )

    # ------------------------------------------
    # XEM THEO NHÂN VIÊN
    # ------------------------------------------
    elif view_mode == "👤 Lịch sử theo Nhân Viên":
        st.subheader("🔍 Lịch sử chấm công cá nhân")
        
        conn = sqlite3.connect('attendance.db')
        # Truy xuất danh sách những người ĐÃ TỪNG chấm công trong Database để hiển thị
        query_all_users = "SELECT DISTINCT ten FROM cham_cong"
        df_all_users = pd.read_sql_query(query_all_users, conn)
        
        if df_all_users.empty:
            st.warning("⚠️ Hệ thống chưa ghi nhận lịch sử chấm công nào.")
        else:
            db_users = sorted(df_all_users['ten'].tolist())
            
            selected_person = st.selectbox("👤 Chọn nhân viên để xem:", ["-- Vui lòng chọn --"] + db_users)
            
            if selected_person != "-- Vui lòng chọn --":
                query = "SELECT ngay AS 'Ngày', gio_in AS 'Giờ IN', gio_out AS 'Giờ OUT', di_tre_phut AS 'Đi Trễ (Phút)' FROM cham_cong WHERE ten = ? ORDER BY ngay DESC"
                df_person = pd.read_sql_query(query, conn, params=(selected_person,))

                if df_person.empty:
                    st.info(f"Nhân viên **{selected_person}** chưa có dữ liệu chấm công.")
                else:
                    total_days = int(df_person['Giờ IN'].notna().sum())
                    total_late = int(df_person['Đi Trễ (Phút)'].fillna(0).sum())
                    
                    st.markdown(f"#### 📊 Thống kê nhanh của **{selected_person}**")
                    col_m1, col_m2 = st.columns(2)
                    col_m1.metric("Tổng số ngày hợp lệ (Có Check-in)", f"{total_days} ngày")
                    col_m2.metric("Tổng số phút đi trễ", f"{total_late} phút", delta_color="inverse")
                    
                    df_person = df_person.fillna("---")
                    st.dataframe(df_person, use_container_width=True)
                    
                    import io
                    from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
                    buffer_person = io.BytesIO()
                    with pd.ExcelWriter(buffer_person, engine='openpyxl') as writer:
                        df_person.to_excel(writer, index=False, sheet_name=selected_person)
                        ws = writer.sheets[selected_person]
                        
                        header_fill = PatternFill(start_color="E26B0A", end_color="E26B0A", fill_type="solid")
                        header_font = Font(color="FFFFFF", bold=True, size=12)
                        center_alignment = Alignment(horizontal='center', vertical='center')
                        thin_border = Border(left=Side(style='thin'), right=Side(style='thin'), top=Side(style='thin'), bottom=Side(style='thin'))

                        for cell in ws[1]:
                            cell.fill = header_fill
                            cell.font = header_font
                            cell.alignment = center_alignment
                            cell.border = thin_border
                        for col in ws.columns:
                            max_length = 0
                            column_letter = col[0].column_letter
                            for cell in col:
                                cell.border = thin_border
                                cell.alignment = center_alignment
                                try:
                                    if len(str(cell.value)) > max_length: max_length = len(str(cell.value))
                                except: pass
                            ws.column_dimensions[column_letter].width = max_length + 5

                    st.download_button(
                        label=f"📄 Tải Excel Lịch Sử của {selected_person}",
                        data=buffer_person.getvalue(),
                        file_name=f"Lich_su_{selected_person}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )
        conn.close()

# ==========================================
# CHỨC NĂNG 4: CÀI ĐẶT HỆ THỐNG
# ==========================================
elif menu_choice == "⚙️ Cài Đặt Hệ Thống":
    st.header("⚙️ Cấu Hình Thông Số Hệ Thống")
    st.info("Khu vực Quản trị: Thiết lập khung giờ làm việc theo ca hoặc theo mùa.")

    gio_in_hien_tai, gio_out_hien_tai = get_system_settings()
    h_in, m_in = map(int, gio_in_hien_tai.split(':'))
    h_out, m_out = map(int, gio_out_hien_tai.split(':'))

    st.markdown(f"**Luật đang áp dụng hôm nay:** Giờ IN: `{gio_in_hien_tai}` | Giờ OUT: `{gio_out_hien_tai}`")
    st.divider()

    st.subheader("📝 Lên lịch luật mới")
    col1, col2 = st.columns(2)
    with col1:
        new_time_in = st.time_input("🕒 Thời gian Yêu cầu Có mặt (Check-IN)", value=time(hour=h_in, minute=m_in))
    with col2:
        new_time_out = st.time_input("🕒 Thời gian Cho phép Ra về (Check-OUT)", value=time(hour=h_out, minute=m_out))

    # Mặc định khuyên dùng từ ngày mai để không làm hỏng dữ liệu hôm nay
    tomorrow = datetime.now() + timedelta(days=1)
    new_date_apply = st.date_input("📅 Bắt đầu áp dụng từ ngày:", value=tomorrow)
    st.caption("Khuyến nghị: Nên áp dụng từ ngày hôm sau để tránh sai lệch dữ liệu điểm danh của ngày hôm nay.")

    if st.button("💾 Lưu Cài Đặt", use_container_width=True):
        new_in_str = new_time_in.strftime('%H:%M')
        new_out_str = new_time_out.strftime('%H:%M')
        new_date_str = new_date_apply.strftime('%Y-%m-%d')

        conn = sqlite3.connect('attendance.db')
        cursor = conn.cursor()
        
        cursor.execute("SELECT id FROM cai_dat WHERE ngay_ap_dung = ?", (new_date_str,))
        exist = cursor.fetchone()
        
        if exist:
            cursor.execute("UPDATE cai_dat SET gio_in_chuan=?, gio_out_chuan=? WHERE id=?", 
                           (new_in_str, new_out_str, exist[0]))
        else:
            cursor.execute("INSERT INTO cai_dat (gio_in_chuan, gio_out_chuan, ngay_ap_dung) VALUES (?, ?, ?)", 
                           (new_in_str, new_out_str, new_date_str))
            
        conn.commit()
        conn.close()

        st.success(f"🎉 Đã lưu cấu hình! Luật ({new_in_str} - {new_out_str}) sẽ chính thức có hiệu lực từ ngày {new_date_str}.")
        st.balloons()