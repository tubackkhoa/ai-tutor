"""Catalog of the simulated apps a scenario agent can use.

Names, groups, and descriptions follow the reference scenarios (Viettel voice
assistant demo). Each tool has a JSON Schema so the model calls it with the
right arguments. ``kind`` is "read" (no change) or "write" (changes data).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from tutor.ports.tools import ToolSpec


@dataclass(frozen=True, slots=True)
class ToolDef:
    name: str
    kind: str
    description: str
    parameters: Mapping[str, object]

    @property
    def app_id(self) -> str:
        return self.name.split(".", 1)[0]

    @property
    def function_name(self) -> str:
        # Function names may not contain dots in the OpenAI tool format.
        return self.name.replace(".", "__")

    def spec(self) -> ToolSpec:
        return ToolSpec(self.function_name, self.description, self.parameters)


@dataclass(frozen=True, slots=True)
class AppDef:
    id: str
    name: str
    group: str
    description: str
    tools: tuple[ToolDef, ...]


def _schema(
    properties: Mapping[str, Mapping[str, object]] | None = None,
    required: tuple[str, ...] = (),
) -> dict[str, object]:
    schema: dict[str, object] = {"type": "object", "properties": dict(properties or {})}
    if required:
        schema["required"] = list(required)
    return schema


def _s(description: str, **extra: object) -> dict[str, object]:
    return {"type": "string", "description": description, **extra}


def _i(description: str, **extra: object) -> dict[str, object]:
    return {"type": "integer", "description": description, **extra}


def _b(description: str) -> dict[str, object]:
    return {"type": "boolean", "description": description}


_AMOUNT = _i("Số tiền, đơn vị đồng (ví dụ 50000)", minimum=1)
_CONTACT = _s("contact_id lấy từ contacts.search")
_PHONE = _s(
    "Số điện thoại, chỉ gồm chữ số (ví dụ 0912345678). Chép đúng từng chữ số người dùng "
    "đọc, không thêm, bớt hay sửa; đọc thiếu hay thừa so với 10 chữ số thì vẫn truyền "
    "nguyên như vậy để công cụ kiểm tra"
)
_DATE = _s("Ngày dạng YYYY-MM-DD")
_DATETIME = _s("Thời điểm dạng YYYY-MM-DDTHH:MM (giờ địa phương)")


def _tool(
    name: str,
    kind: str,
    description: str,
    properties: Mapping[str, Mapping[str, object]] | None = None,
    required: tuple[str, ...] = (),
) -> ToolDef:
    return ToolDef(name, kind, description, _schema(properties, required))


APPS: dict[str, AppDef] = {}


def _app(app_id: str, name: str, group: str, description: str, *tools: ToolDef) -> None:
    APPS[app_id] = AppDef(app_id, name, group, description, tools)


# --- Tổng đài 198 -----------------------------------------------------------
_app(
    "tiep_nhan",
    "AG1 Tiếp nhận",
    "telecom",
    "Hiểu ý định, phân loại yêu cầu, chuyển điện thoại viên, kết thúc cuộc gọi; "
    "ticket được chốt và ghi qua cổng K11",
    _tool(
        "tiep_nhan.classify",
        "write",
        "Phân loại yêu cầu của khách theo Nhóm, Thể loại, Loại; gọi ngay sau câu "
        "đầu tiên khách nêu vấn đề",
        {
            "nhom": _s("Nhóm, ví dụ 'Báo hỏng DV di động' hoặc 'Yêu cầu chung'"),
            "the_loai": _s("Thể loại, ví dụ 'Mobile Internet 4G', 'Thoại và SMS'"),
            "loai": _s("Loại, ví dụ 'Lỗi không truy cập được', 'Không gọi được'"),
        },
        ("nhom", "the_loai", "loai"),
    ),
    _tool(
        "tiep_nhan.transfer_to_agent",
        "write",
        "Chuyển cuộc gọi cho điện thoại viên kèm ticket đang điền; dùng khi khách "
        "muốn gặp nhân viên hoặc xác thực thất bại",
        {"ly_do": _s("Lý do chuyển, một câu ngắn")},
        ("ly_do",),
    ),
    _tool(
        "tiep_nhan.end_call",
        "write",
        "Kết thúc cuộc gọi sau lời chào tạm biệt; ticket được chốt",
        {
            "nguyen_nhan": _s("Nguyên nhân sự cố đã xác định (nếu có)"),
            "ket_qua": _s("Kết quả cuộc gọi, một câu ngắn"),
        },
    ),
)
_app(
    "tra_cuu",
    "AG2 Tra cứu",
    "telecom",
    "Đọc trạng thái thuê bao, trạm khu vực, gói cước và mức dùng data của số "
    "đang gọi, và bảng gói cước Viettel; chỉ đọc",
    _tool(
        "tra_cuu.verify_identity",
        "read",
        "Xác thực chủ thuê bao đang gọi bằng 4 số cuối giấy tờ đăng ký; sai được "
        "thử lại 1 lần",
        {"id_last4": _s("Đúng 4 chữ số khách đọc, ví dụ '4567'")},
        ("id_last4",),
    ),
    _tool(
        "tra_cuu.subscriber_status",
        "read",
        "Trạng thái thuê bao đang gọi: loại thuê bao, chiều hoạt động; cần xác "
        "thực trước",
    ),
    _tool(
        "tra_cuu.area_status",
        "read",
        "Tình trạng trạm phát sóng ở khu vực của thuê bao và sự cố đang có; cần "
        "xác thực trước",
    ),
    _tool(
        "tra_cuu.data_usage",
        "read",
        "Gói data đang dùng (giá, dung lượng, chu kỳ, hạn), dung lượng đã dùng "
        "hôm nay và giờ hết, giờ có lại; cần xác thực trước",
    ),
    _tool(
        "tra_cuu.addon_offers",
        "read",
        "Gói data mua thêm gợi ý khi hết data ngày: giá, dung lượng, hạn dùng, cú "
        "pháp đăng ký, tự gia hạn và cách hủy; cần xác thực trước",
    ),
    _tool(
        "tra_cuu.package_info",
        "read",
        "Thông tin một gói cước Viettel theo mã: giá, hạn dùng, dung lượng, ưu "
        "đãi, điều kiện, còn mở đăng ký không, tự gia hạn, cú pháp đăng ký và "
        "hủy; không cần xác thực",
        {"code": _s("Mã gói, ví dụ 'ST10K' hoặc 'SD70'")},
        ("code",),
    ),
    _tool(
        "tra_cuu.list_packages",
        "read",
        "Danh sách gói cước Viettel theo nhóm, mỗi gói có mã, giá, hạn dùng, dung "
        "lượng; không cần xác thực",
        {"nhom": _s("Nhóm gói", enum=["ngay", "thang", "5g", "tat_ca"])},
    ),
)

# --- Personal assistant apps -------------------------------------------------
_app(
    "contacts",
    "Danh bạ",
    "communication",
    "Tìm người, số điện thoại, quan hệ",
    _tool(
        "contacts.search",
        "read",
        "Tìm liên hệ theo tên, quan hệ hoặc số điện thoại; so chuỗi con, không "
        "phân biệt hoa thường và dấu; không truyền query thì trả cả danh bạ",
        {"query": _s("Tên, quan hệ (ví dụ 'mẹ') hoặc số điện thoại")},
    ),
    _tool(
        "contacts.get",
        "read",
        "Chi tiết liên hệ",
        {"contact_id": _CONTACT},
        ("contact_id",),
    ),
    _tool(
        "contacts.update",
        "write",
        "Sửa số/email liên hệ",
        {"contact_id": _CONTACT, "phone": _PHONE, "email": _s("Email mới")},
        ("contact_id",),
    ),
)
_app(
    "bill_payment",
    "Thanh toán hoá đơn",
    "finance",
    "Điện, nước, internet, truyền hình, học phí",
    _tool("bill_payment.list_bills", "read", "Hoá đơn chưa thanh toán"),
    _tool(
        "bill_payment.pay",
        "write",
        "Thanh toán hoá đơn bằng ví điện tử hoặc tài khoản ngân hàng",
        {
            "bill_id": _s("bill_id lấy từ bill_payment.list_bills"),
            "source": _s("Nguồn tiền", enum=["ewallet", "bank"]),
            "account_id": _s("Tài khoản ngân hàng khi source là bank (tuỳ chọn)"),
        },
        ("bill_id", "source"),
    ),
    _tool(
        "bill_payment.schedule_autopay",
        "write",
        "Bật tự động thanh toán",
        {
            "bill_id": _s("bill_id lấy từ bill_payment.list_bills"),
            "source": _s("Nguồn tiền", enum=["ewallet", "bank"]),
        },
        ("bill_id", "source"),
    ),
)
_app(
    "ewallet",
    "Ví điện tử",
    "finance",
    "Ví điện tử: nạp, chuyển, thanh toán QR, nạp điện thoại",
    _tool("ewallet.get_balance", "read", "Số dư ví"),
    _tool(
        "ewallet.transfer",
        "write",
        "Chuyển tiền ví tới liên hệ hoặc số điện thoại. Bắt buộc một trong: "
        "contact_id hoặc phone; bắt buộc: amount",
        {
            "contact_id": _CONTACT,
            "phone": _PHONE,
            "amount": _AMOUNT,
            "note": _s("Lời nhắn"),
        },
        ("amount",),
    ),
    _tool(
        "ewallet.topup_mobile",
        "write",
        "Nạp tiền điện thoại",
        {"phone": _PHONE, "amount": _AMOUNT},
        ("phone", "amount"),
    ),
    _tool(
        "ewallet.pay_qr",
        "write",
        "Thanh toán QR của một quán/merchant bằng ví; merchant_id lấy từ "
        "food_delivery.list_restaurants (trường merchant_id của quán)",
        {"merchant_id": _s("merchant_id của quán"), "amount": _AMOUNT},
        ("merchant_id", "amount"),
    ),
)
_app(
    "banking",
    "Ngân hàng",
    "finance",
    "Số dư, lịch sử giao dịch, chuyển khoản, tiết kiệm",
    _tool("banking.get_balance", "read", "Số dư các tài khoản"),
    _tool(
        "banking.list_transactions",
        "read",
        "Giao dịch gần đây",
        {"limit": _i("Số giao dịch tối đa", minimum=1, maximum=20)},
    ),
    _tool("banking.list_beneficiaries", "read", "Người thụ hưởng đã lưu"),
    _tool(
        "banking.transfer",
        "write",
        "Chuyển tiền cho người thụ hưởng",
        {
            "beneficiary_id": _s("beneficiary_id lấy từ banking.list_beneficiaries"),
            "amount": _AMOUNT,
            "note": _s("Nội dung chuyển khoản"),
        },
        ("beneficiary_id", "amount"),
    ),
    _tool(
        "banking.open_savings",
        "write",
        "Gửi tiết kiệm",
        {"amount": _AMOUNT, "term_months": _i("Kỳ hạn (tháng)", minimum=1, maximum=36)},
        ("amount", "term_months"),
    ),
)
_app(
    "sms",
    "Tin nhắn SMS",
    "communication",
    "Nhắn tin SMS",
    _tool(
        "sms.send",
        "write",
        "Gửi SMS cho liên hệ hoặc số điện thoại. Bắt buộc một trong: contact_id "
        "hoặc phone_number; bắt buộc: content",
        {
            "contact_id": _CONTACT,
            "phone_number": _PHONE,
            "content": _s("Nội dung tin nhắn"),
        },
        ("content",),
    ),
    _tool(
        "sms.read_recent",
        "read",
        "Tin nhắn gần đây",
        {"limit": _i("Số tin tối đa", minimum=1, maximum=20)},
    ),
)
_app(
    "phone",
    "Gọi điện",
    "communication",
    "Gọi thoại qua số hoặc liên hệ",
    _tool(
        "phone.call",
        "write",
        "Gọi thoại cho liên hệ hoặc số điện thoại. Bắt buộc một trong: contact_id "
        "hoặc phone_number",
        {"contact_id": _CONTACT, "phone_number": _PHONE},
    ),
    _tool(
        "phone.recent_calls",
        "read",
        "Cuộc gọi gần đây/nhỡ",
        {"missed_only": _b("Chỉ cuộc gọi nhỡ")},
    ),
)
_app(
    "chat_ott",
    "Nhắn tin OTT",
    "communication",
    "Nhắn tin, gửi ảnh/vị trí, gọi nhóm qua ứng dụng chat",
    _tool("chat_ott.list_chats", "read", "Danh sách cuộc trò chuyện/nhóm"),
    _tool(
        "chat_ott.read_chat",
        "read",
        "Đọc tin gần đây trong cuộc trò chuyện",
        {"chat_id": _s("chat_id lấy từ chat_ott.list_chats")},
        ("chat_id",),
    ),
    _tool(
        "chat_ott.send_message",
        "write",
        "Gửi tin vào cuộc trò chuyện",
        {
            "chat_id": _s("chat_id lấy từ chat_ott.list_chats"),
            "content": _s("Nội dung"),
        },
        ("chat_id", "content"),
    ),
    _tool(
        "chat_ott.send_location",
        "write",
        "Gửi vị trí hiện tại",
        {"chat_id": _s("chat_id lấy từ chat_ott.list_chats")},
        ("chat_id",),
    ),
    _tool(
        "chat_ott.call",
        "write",
        "Gọi thoại/video qua OTT",
        {"chat_id": _s("chat_id lấy từ chat_ott.list_chats"), "video": _b("Gọi video")},
        ("chat_id",),
    ),
)
_app(
    "email",
    "Email",
    "communication",
    "Đọc, tìm, soạn và gửi email",
    _tool(
        "email.list",
        "read",
        "Danh sách email, lọc được theo chưa đọc",
        {"unread_only": _b("Chỉ email chưa đọc")},
    ),
    _tool(
        "email.read",
        "read",
        "Đọc nội dung email",
        {"email_id": _s("email_id")},
        ("email_id",),
    ),
    _tool(
        "email.send",
        "write",
        "Gửi email (lưu vào thư đã gửi)",
        {
            "to": _s("Địa chỉ email người nhận"),
            "subject": _s("Tiêu đề"),
            "body": _s("Nội dung"),
        },
        ("to", "subject", "body"),
    ),
    _tool(
        "email.create_draft",
        "write",
        "Soạn và lưu email nháp, chưa gửi",
        {
            "to": _s("Địa chỉ email người nhận"),
            "subject": _s("Tiêu đề"),
            "body": _s("Nội dung"),
        },
        ("to", "subject", "body"),
    ),
    _tool(
        "email.reply",
        "write",
        "Trả lời email",
        {"email_id": _s("email_id"), "body": _s("Nội dung trả lời")},
        ("email_id", "body"),
    ),
    _tool(
        "email.archive",
        "write",
        "Lưu trữ/xoá email",
        {"email_id": _s("email_id")},
        ("email_id",),
    ),
)
_app(
    "calendar",
    "Lịch",
    "planning",
    "Sự kiện, cuộc hẹn, lịch họp",
    _tool(
        "calendar.list_events",
        "read",
        "Danh sách sự kiện, lọc được theo khoảng ngày",
        {"start_date": _DATE, "end_date": _DATE},
    ),
    _tool(
        "calendar.create_event",
        "write",
        "Tạo sự kiện",
        {
            "title": _s("Tên sự kiện"),
            "start": _DATETIME,
            "end": _DATETIME,
            "location": _s("Địa điểm"),
        },
        ("title", "start"),
    ),
    _tool(
        "calendar.update_event",
        "write",
        "Sửa sự kiện",
        {
            "event_id": _s("event_id"),
            "title": _s("Tên mới"),
            "start": _DATETIME,
            "end": _DATETIME,
            "location": _s("Địa điểm"),
        },
        ("event_id",),
    ),
    _tool(
        "calendar.cancel_event",
        "write",
        "Huỷ sự kiện",
        {"event_id": _s("event_id")},
        ("event_id",),
    ),
)
_app(
    "reminders",
    "Nhắc việc",
    "planning",
    "Nhắc theo thời điểm hoặc vị trí",
    _tool("reminders.list", "read", "Danh sách nhắc việc"),
    _tool(
        "reminders.create",
        "write",
        "Tạo nhắc việc",
        {
            "title": _s("Nội dung nhắc"),
            "time": _DATETIME,
            "location": _s("Nhắc khi đến địa điểm"),
        },
        ("title",),
    ),
    _tool(
        "reminders.complete",
        "write",
        "Đánh dấu xong",
        {"reminder_id": _s("reminder_id")},
        ("reminder_id",),
    ),
    _tool(
        "reminders.delete",
        "write",
        "Xoá nhắc việc",
        {"reminder_id": _s("reminder_id")},
        ("reminder_id",),
    ),
)
_app(
    "alarm",
    "Báo thức",
    "planning",
    "Tạo, sửa, xoá báo thức",
    _tool("alarm.list", "read", "Danh sách báo thức"),
    _tool(
        "alarm.create",
        "write",
        "Tạo báo thức",
        {
            "time": _s("Giờ dạng HH:MM"),
            "label": _s("Nhãn"),
            "repeat": _s("Lặp lại, ví dụ 'hằng ngày', 'thứ 2-6'"),
        },
        ("time",),
    ),
    _tool(
        "alarm.update",
        "write",
        "Sửa giờ/nhãn báo thức",
        {
            "alarm_id": _s("alarm_id"),
            "time": _s("Giờ mới HH:MM"),
            "label": _s("Nhãn mới"),
        },
        ("alarm_id",),
    ),
    _tool(
        "alarm.delete",
        "write",
        "Xoá báo thức",
        {"alarm_id": _s("alarm_id")},
        ("alarm_id",),
    ),
)
_app(
    "tasks",
    "Việc cần làm",
    "planning",
    "Danh sách công việc có hạn",
    _tool("tasks.list", "read", "Danh sách việc"),
    _tool(
        "tasks.add",
        "write",
        "Thêm việc",
        {"title": _s("Tên việc"), "due": _DATE},
        ("title",),
    ),
    _tool(
        "tasks.complete",
        "write",
        "Hoàn thành việc",
        {"task_id": _s("task_id")},
        ("task_id",),
    ),
)
_app(
    "medication",
    "Nhắc uống thuốc",
    "health",
    "Lịch uống thuốc do người dùng đặt",
    _tool("medication.list", "read", "Lịch thuốc"),
    _tool(
        "medication.add",
        "write",
        "Thêm nhắc thuốc",
        {
            "name": _s("Tên thuốc"),
            "time": _s("Giờ uống HH:MM"),
            "dosage": _s("Liều dùng"),
        },
        ("name", "time"),
    ),
    _tool(
        "medication.log_taken",
        "write",
        "Ghi đã uống",
        {"medication_id": _s("medication_id")},
        ("medication_id",),
    ),
    _tool(
        "medication.remove",
        "write",
        "Xoá lịch thuốc",
        {"medication_id": _s("medication_id")},
        ("medication_id",),
    ),
)
_app(
    "subscriptions",
    "Gói đăng ký",
    "finance",
    "Các gói dịch vụ trả phí định kỳ (xem phim, nghe nhạc, lưu trữ, phòng tập): "
    "xem danh sách, huỷ gói",
    _tool(
        "subscriptions.list",
        "read",
        "Danh sách gói đăng ký: tên, giá, ngày gia hạn tiếp theo, trạng thái",
    ),
    _tool(
        "subscriptions.cancel",
        "write",
        "Huỷ một gói đăng ký",
        {"subscription_id": _s("subscription_id lấy từ subscriptions.list")},
        ("subscription_id",),
    ),
)
_app(
    "ride_hailing",
    "Đặt xe",
    "mobility",
    "Đặt xe máy/ô tô công nghệ",
    _tool(
        "ride_hailing.get_quotes",
        "read",
        "Báo giá và thời gian đón",
        {
            "destination": _s("Điểm đến"),
            "pickup": _s("Điểm đón (mặc định: vị trí hiện tại)"),
        },
        ("destination",),
    ),
    _tool(
        "ride_hailing.book",
        "write",
        "Đặt chuyến",
        {"quote_id": _s("quote_id lấy từ ride_hailing.get_quotes")},
        ("quote_id",),
    ),
    _tool(
        "ride_hailing.cancel",
        "write",
        "Huỷ chuyến",
        {"ride_id": _s("ride_id")},
        ("ride_id",),
    ),
    _tool("ride_hailing.get_ride", "read", "Trạng thái chuyến hiện tại"),
)
_app(
    "food_delivery",
    "Đặt đồ ăn",
    "food",
    "Tìm quán, đặt món giao tận nơi",
    _tool(
        "food_delivery.list_restaurants",
        "read",
        "Danh sách quán giao tận nơi quanh đây (tên, nhóm món, đánh giá)",
        {"query": _s("Món hoặc tên quán (tuỳ chọn)")},
    ),
    _tool(
        "food_delivery.get_menu",
        "read",
        "Thực đơn quán",
        {"restaurant_id": _s("restaurant_id")},
        ("restaurant_id",),
    ),
    _tool("food_delivery.order_history", "read", "Đơn đã đặt gần đây"),
    _tool(
        "food_delivery.place_order",
        "write",
        "Đặt đơn",
        {
            "restaurant_id": _s("restaurant_id"),
            "items": {
                "type": "array",
                "description": "Các món",
                "items": _schema(
                    {
                        "item_id": _s("item_id trong thực đơn"),
                        "quantity": _i("Số lượng", minimum=1),
                    },
                    ("item_id", "quantity"),
                ),
            },
            "payment": _s("Cách trả tiền", enum=["ewallet", "cash"]),
        },
        ("restaurant_id", "items"),
    ),
    _tool(
        "food_delivery.cancel_order",
        "write",
        "Huỷ đơn đang chờ",
        {"order_id": _s("order_id")},
        ("order_id",),
    ),
)
_app(
    "maps",
    "Bản đồ",
    "mobility",
    "Tìm địa điểm, chỉ đường, thời gian di chuyển",
    _tool(
        "maps.search_place",
        "read",
        "Tìm địa điểm theo từ khoá (khớp theo từ khoá: chỉ cần một từ của query "
        "có trong tên/loại/mô tả/địa chỉ), gần vị trí tuỳ chọn",
        {"query": _s("Từ khoá")},
        ("query",),
    ),
    _tool(
        "maps.get_route",
        "read",
        "Chỉ đường và thời gian dự kiến",
        {
            "destination": _s("Điểm đến hoặc place_id"),
            "mode": _s("Phương tiện", enum=["xe_may", "o_to", "di_bo"]),
        },
        ("destination",),
    ),
    _tool(
        "maps.save_place",
        "write",
        "Lưu địa điểm yêu thích",
        {
            "place_id": _s("place_id lấy từ maps.search_place"),
            "label": _s("Tên gợi nhớ"),
        },
        ("place_id",),
    ),
)
_app(
    "weather",
    "Thời tiết",
    "information",
    "Hiện tại và dự báo theo địa điểm",
    _tool(
        "weather.get_current",
        "read",
        "Thời tiết hiện tại",
        {"location": _s("Thành phố (mặc định: nơi người dùng ở)")},
    ),
    _tool(
        "weather.get_forecast",
        "read",
        "Dự báo theo ngày",
        {"location": _s("Thành phố"), "days": _i("Số ngày", minimum=1, maximum=3)},
    ),
)
_app(
    "gold_price",
    "Giá vàng",
    "information",
    "Giá vàng SJC, nhẫn, thế giới",
    _tool(
        "gold_price.get_price",
        "read",
        "Giá mua/bán theo loại",
        {"type": _s("Loại vàng", enum=["sjc", "ring", "world"])},
        ("type",),
    ),
)
_app(
    "music",
    "Nghe nhạc",
    "media",
    "Phát nhạc, playlist",
    _tool(
        "music.list_tracks",
        "read",
        "Thư viện bài hát và playlist",
        {"query": _s("Tên bài/ca sĩ (tuỳ chọn)")},
    ),
    _tool(
        "music.play",
        "write",
        "Phát một bài hoặc một playlist. Bắt buộc một trong: track_id hoặc playlist_id",
        {"track_id": _s("track_id"), "playlist_id": _s("playlist_id")},
    ),
    _tool(
        "music.control",
        "write",
        "Tạm dừng/tiếp tục/chuyển bài/âm lượng",
        {
            "action": _s(
                "Thao tác",
                enum=[
                    "pause",
                    "resume",
                    "next",
                    "previous",
                    "volume_up",
                    "volume_down",
                ],
            )
        },
        ("action",),
    ),
    _tool(
        "music.add_to_playlist",
        "write",
        "Thêm bài vào playlist",
        {"track_id": _s("track_id"), "playlist_id": _s("playlist_id")},
        ("track_id", "playlist_id"),
    ),
)
_app(
    "tv",
    "Truyền hình",
    "media",
    "Kênh, lịch phát sóng, ghi hình",
    _tool(
        "tv.guide",
        "read",
        "Danh sách kênh đang có và lịch phát sóng (gọi trước khi chuyển kênh)",
    ),
    _tool(
        "tv.tune",
        "write",
        "Chuyển kênh (tự bật TV nếu đang tắt); kênh phải có trong channels của tv.guide",
        {"channel": _s("Tên kênh, ví dụ 'VTV1'")},
        ("channel",),
    ),
    _tool(
        "tv.control",
        "write",
        "Bật/tắt/âm lượng TV",
        {
            "action": _s(
                "Thao tác", enum=["on", "off", "volume_up", "volume_down", "mute"]
            )
        },
        ("action",),
    ),
    _tool(
        "tv.record",
        "write",
        "Đặt ghi hình chương trình",
        {"channel": _s("Tên kênh"), "program": _s("Tên chương trình trong tv.guide")},
        ("channel", "program"),
    ),
)
_app(
    "smart_home",
    "Nhà thông minh",
    "home",
    "Điều khiển đèn, quạt, điều hoà, rèm, ổ cắm theo phòng/tầng",
    _tool(
        "smart_home.get_status",
        "read",
        "Lấy thiết bị và trạng thái; lọc theo phòng/tầng/loại; không lọc thì trả "
        "về cả danh sách ngữ cảnh (scenes) đã lưu",
        {
            "room": _s("Phòng"),
            "device_type": _s("Loại", enum=["light", "fan", "climate", "switch"]),
        },
    ),
    _tool(
        "smart_home.light_set",
        "write",
        "Bật/tắt/chỉnh sáng đèn",
        {
            "device_id": _s("device_id"),
            "on": _b("Bật hay tắt"),
            "brightness": _i("Độ sáng %", minimum=1, maximum=100),
        },
        ("device_id",),
    ),
    _tool(
        "smart_home.fan_set",
        "write",
        "Bật/tắt/chỉnh tốc độ quạt",
        {
            "device_id": _s("device_id"),
            "on": _b("Bật hay tắt"),
            "speed": _i("Tốc độ 1-3", minimum=1, maximum=3),
        },
        ("device_id",),
    ),
    _tool(
        "smart_home.climate_set",
        "write",
        "Đặt chế độ/nhiệt độ điều hoà",
        {
            "device_id": _s("device_id"),
            "on": _b("Bật hay tắt"),
            "mode": _s("Chế độ", enum=["cool", "dry", "fan", "auto"]),
            "temperature": _i("Nhiệt độ °C", minimum=16, maximum=30),
        },
        ("device_id",),
    ),
    _tool(
        "smart_home.switch_set",
        "write",
        "Bật/tắt ổ cắm, rèm, TV thông minh",
        {"device_id": _s("device_id"), "on": _b("Bật/mở hay tắt/đóng")},
        ("device_id", "on"),
    ),
    _tool(
        "smart_home.scene_run",
        "write",
        "Chạy ngữ cảnh đã đặt sẵn (đi ngủ, ra khỏi nhà...)",
        {"scene_id": _s("scene_id lấy từ smart_home.get_status")},
        ("scene_id",),
    ),
)
_app(
    "library",
    "Thư viện",
    "personal",
    "Tìm sách trong thư viện, đặt giữ sách để mượn",
    _tool(
        "library.search",
        "read",
        "Tìm sách theo tên sách hoặc tác giả; không có query thì trả mọi sách",
        {"query": _s("Tên sách hoặc tác giả")},
    ),
    _tool(
        "library.reserve",
        "write",
        "Đặt giữ một cuốn sách (sách đang có thì giữ tại quầy, đang cho mượn thì "
        "xếp hàng chờ)",
        {"book_id": _s("book_id lấy từ library.search")},
        ("book_id",),
    ),
)

TOOLS: dict[str, ToolDef] = {
    tool.name: tool for app in APPS.values() for tool in app.tools
}
BY_FUNCTION_NAME: dict[str, ToolDef] = {
    tool.function_name: tool for tool in TOOLS.values()
}
