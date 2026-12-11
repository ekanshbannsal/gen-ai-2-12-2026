import os
import fitz
from PIL import Image, ImageDraw, ImageFont

OUT_PDF = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "web301_midsem_scanned.pdf")

PAGES = [
    {
        "header": "WEB 301 - Advance Frontend Engineering | Midsem Phase 2",
        "footer": "Department of Computer Science - Examination Guidelines",
        "page_num": "Page 1 of 8",
        "blocks": [
            ("WEB 301 — Advance Frontend Engineering", True),
            ("Home Work : kal dekhunga class me", True),
            ("1. Examination Details", True),
            ("Kal class me check hoga.", False),
            ("2. Dataset and Submission Links", True),
            (
                "JSON Dataset: Phase 2 Datasets — Google Doc. Students must copy only the dataset file "
                "corresponding to their assigned problem statement (P0-P9) into the src/data/ directory.",
                False,
            ),
            ("3. General Instructions", True),
            (
                "1. Project Setup: Set up a React project using Vite before the examination. Install React "
                "Router in advance using npm i react-router, as package installation will not be possible offline.",
                False,
            ),
        ],
    },
    {
        "header": "WEB 301 - Advance Frontend Engineering | Midsem Phase 2",
        "footer": "Department of Computer Science - Examination Guidelines",
        "page_num": "Page 2 of 8",
        "blocks": [
            (
                "2. Dataset Usage: Use only the provided local dataset. Do not modify its structure or use APIs, "
                "fetch(), or external data sources.",
                False,
            ),
            (
                "3. Mandatory React Concepts: Functional Components and JSX, Props and variables, useState and "
                "controlled inputs, map(), filter(), and find(), Conditional rendering, React Router "
                "(BrowserRouter, Routes, Route, and Link), and Dynamic routes (/:id) and useParams().",
                False,
            ),
            (
                "4. Router Imports: Import routing components from react-router, as covered in class. "
                "5. State Management: Maintain the main application state in App.jsx using useState. Pass the data "
                "and relevant action functions to pages through props.",
                False,
            ),
            (
                "6. Reusable Components: Create reusable components wherever appropriate to avoid unnecessary "
                "code duplication. 7. Restrictions: Do not use concepts or libraries not taught in class, including "
                "Context API, Redux, UI kits, or CSS frameworks.",
                False,
            ),
            (
                "8. List Rendering: Use appropriate key props while rendering lists. 9. Functionality: The "
                "application must be fully functional. Basic CSS may be used to improve the user interface. "
                "10. State Persistence During Navigation: State may reset on browser refresh, however it must "
                "remain intact when navigating between pages using React Router Link.",
                False,
            ),
            (
                "11. GitHub Submission: Push the complete project to a public GitHub repository named "
                "yourname-midsem-phase2. Do not upload the node_modules folder. "
                "12. README File: Include a README.md containing Student name, Roll number, Assigned problem "
                "statement number, and instructions to run npm install and npm run dev.",
                False,
            ),
            ("4. Common Application Structure", True),
            (
                "All problem statements follow the same four-page structure. The dataset, action button, and "
                "one special rule vary according to the assigned problem statement.",
                False,
            ),
        ],
    },
    {
        "header": "WEB 301 - Advance Frontend Engineering | Midsem Phase 2",
        "footer": "Department of Computer Science - Examination Guidelines",
        "page_num": "Page 3 of 8",
        "blocks": [
            ("File Responsibilities and Folder Layout", True),
            (
                "src/ contains data/<dataset>.js, components/Navbar.jsx, components/<Item>Card.jsx, "
                "pages/Home.jsx, pages/<List>.jsx, pages/<Item>Details.jsx, pages/<Saved>.jsx, App.jsx, and main.jsx.",
                False,
            ),
            (
                "data/<dataset>.js contains the provided local dataset. components/Navbar.jsx provides navigation "
                "links and the live saved-item count. components/<Item>Card.jsx displays an individual item and its actions.",
                False,
            ),
            (
                "pages/Home.jsx displays the application title, introduction, and summary counts. pages/<List>.jsx "
                "displays the searchable and filterable item list. pages/<Item>Details.jsx displays all details of "
                "a selected item. pages/<Saved>.jsx displays only the items on which the required action has been "
                "performed. App.jsx manages application state, action functions, and routes.",
                False,
            ),
            (
                "Note: Replace placeholders such as <Item>, <List>, <Saved>, and <dataset> with names "
                "appropriate to the assigned problem statement.",
                False,
            ),
        ],
    },
    {
        "header": "WEB 301 - Advance Frontend Engineering | Midsem Phase 2",
        "footer": "Department of Computer Science - Examination Guidelines",
        "page_num": "Page 4 of 8",
        "blocks": [
            ("Problem Statements: P0, P1 and P2", True),
            (
                "P0 — Library Book Manager (File: books.js | Routes: /, /books, /books/:id, /issued): "
                "Create a reusable BookCard showing title, author, genre and available copies. Badge is Available "
                "if availableCopies > 0, otherwise Not Available. Issue button sets isIssued true and decrements "
                "availableCopies by 1; Return sets isIssued false and increments availableCopies by 1. Dropdown "
                "filter covers genre (All, Biography, Fiction, Technology, Self-Help). /issued shows only issued "
                "books, or No books issued yet.",
                False,
            ),
            (
                "P1 — Hostel Room Booking (File: rooms.js | Routes: /, /rooms, /rooms/:id, /my-booking): "
                "Create RoomCard showing room number, block, type, rent per month and beds left (capacity minus "
                "occupied). Badge is Full if occupied === capacity, otherwise N beds left. Special rule: only one "
                "room can be booked at a time; while a room is booked, every other room shows Already booked "
                "another room instead of the Book button. Dropdown filter covers type (All, AC, Non-AC).",
                False,
            ),
            (
                "P2 — College Fest Events (File: events.js | Routes: /, /events, /events/:id, /registered): "
                "Create EventCard showing name, category, date, fee and seats left.",
                False,
            ),
        ],
    },
    {
        "header": "WEB 301 - Advance Frontend Engineering | Midsem Phase 2",
        "footer": "Department of Computer Science - Examination Guidelines",
        "page_num": "Page 5 of 8",
        "blocks": [
            (
                "P2 continued: Show Free if fee is 0, otherwise Rs fee. Register button sets isRegistered true and "
                "increments registered by 1. If seats left is 0 and not registered, show Housefull instead of the "
                "button. Show a Filling Fast badge when seats left is between 1 and 5. Dropdown filter covers "
                "category (All, Technical, Cultural, Sports). /registered shows registered events and total fee.",
                False,
            ),
            (
                "P3 — Recipe Book (File: recipes.js | Routes: /, /recipes, /recipes/:id, /favourites): "
                "Create RecipeCard showing emoji, name, cuisine, cooking time (min) and difficulty. Badge is Veg "
                "or Non-Veg, with extra badge Quick if cookingTime <= 20. Special rule: add a second dropdown to "
                "sort by cooking time (Low to High, High to Low) by sorting a copy ([...list].sort()), never the "
                "state array. /favourites shows favourite recipes and their total cooking time.",
                False,
            ),
            (
                "P4 — Doctor Appointment (File: doctors.js | Routes: /, /doctors, /doctors/:id, /appointments): "
                "Create DoctorCard showing name, specialization, experience, fee and rating. Badge is Available "
                "Today if isAvailableToday is true and availableSlots > 0, with extra badge Senior Doctor if "
                "experience >= 10. Special rule: show Not Available Today when isAvailableToday is false, and "
                "No Slots Left when slots are 0.",
                False,
            ),
        ],
    },
    {
        "header": "WEB 301 - Advance Frontend Engineering | Midsem Phase 2",
        "footer": "Department of Computer Science - Examination Guidelines",
        "page_num": "Page 6 of 8",
        "blocks": [
            (
                "P4 continued: Dropdown filter covers specialization (All, Cardiologist, Dermatologist, Orthopedic, "
                "Pediatrician, Dentist). /appointments shows booked doctors and total consultation fee.",
                False,
            ),
            (
                "P5 — Job Portal (File: jobs.js | Routes: /, /jobs, /jobs/:id, /applied): "
                "Create JobCard showing title, company, location, mode and package (LPA). Badge is Fresher Friendly "
                "if experienceRequired === 0, otherwise N yrs exp. Special rule: maximum 3 applications; when 3 "
                "jobs are applied, other jobs show Limit reached (3/3) instead of Apply and the list page shows "
                "a warning at the top. Dropdown filter covers mode (All, Remote, Onsite, Hybrid).",
                False,
            ),
            (
                "P6 — Music Playlist (File: songs.js | Routes: /, /songs, /songs/:id, /playlist): "
                "Create SongCard showing title, artist, genre and duration. Special rule: duration is in seconds "
                "and must be displayed as m:ss (268 -> 4:28) using a helper function. Badge Trending if streams >= "
                "1000000. Dropdown filter covers genre (All, Romantic, Motivational, Sufi, Punjabi).",
                False,
            ),
            (
                "P7 — Bike Rental (File: bikes.js | Routes: /, /bikes, /bikes/:id, /rented): "
                "Create BikeCard showing name, brand, type, price per hour and location.",
                False,
            ),
        ],
    },
    {
        "header": "WEB 301 - Advance Frontend Engineering | Midsem Phase 2",
        "footer": "Department of Computer Science - Examination Guidelines",
        "page_num": "Page 7 of 8",
        "blocks": [
            (
                "P7 continued: Badge Available if isAvailable is true, otherwise Under Maintenance. Show engine as "
                "Electric when engineCC is 0, otherwise N cc. Special rule: Details page has an hours counter (- / +) "
                "with its own useState from 1 to 12 hours, showing Total Rent = pricePerHour x hours.",
                False,
            ),
            (
                "P8 — Pet Adoption (File: pets.js | Routes: /, /pets, /pets/:id, /adopted): "
                "Create PetCard showing emoji, name, type, breed and age. Special rule: if ageMonths < 12 show N "
                "months, otherwise full years (26 -> 2 years). Badge Vaccinated or Vaccination Pending; an "
                "unvaccinated pet cannot be adopted and shows Vaccination Pending instead of the Adopt button.",
                False,
            ),
            (
                "P9 — Campus Placement Drive (File: companies.js | Routes: /, /companies, /companies/:id, /applications): "
                "Create CompanyCard showing name, role, package (LPA), location and drive date. Import myProfile "
                "from the dataset (branch CSE, CGPA 7.5) and show it on Home. Special rule: a company is Eligible "
                "only if myProfile.cgpa >= minCGPA and eligibleBranches includes myProfile.branch. Extra badge "
                "Dream Company if packageLPA >= 10. Dropdown filter: All, Eligible, Not Eligible.",
                False,
            ),
        ],
    },
    {
        "header": "WEB 301 - Advance Frontend Engineering | Midsem Phase 2",
        "footer": "Department of Computer Science - Examination Guidelines",
        "page_num": "Page 8 of 8",
        "blocks": [
            (
                "8. Home shows total companies, eligible companies and applied companies. /applications shows "
                "applied companies, or No applications yet.",
                False,
            ),
        ],
    },
]


def load_font(size, bold=False):
    candidates = (
        ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc"]
        if bold
        else ["/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc"]
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def wrap_text(draw, text, font, max_width):
    words = text.split()
    lines, cur = [], ""
    for w in words:
        test = f"{cur} {w}".strip()
        bbox = draw.textbbox((0, 0), test, font=font)
        if bbox[2] - bbox[0] <= max_width:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def create_scanned_pdf(out_path=OUT_PDF):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    W, H = 2480, 3508
    f_hdr = load_font(40, bold=True)
    f_sec = load_font(54, bold=True)
    f_body = load_font(48, bold=False)
    f_ftr = load_font(36, bold=False)

    pdf = fitz.open()
    for idx, pdata in enumerate(PAGES, 1):
        img = Image.new("RGB", (W, H), (252, 252, 250))
        draw = ImageDraw.Draw(img)

        draw.text((160, 130), pdata["header"], fill=(30, 30, 30), font=f_hdr)
        draw.line([(160, 195), (W - 160, 195)], fill=(120, 120, 120), width=3)

        y = 310
        for text, is_heading in pdata["blocks"]:
            font = f_sec if is_heading else f_body
            lines = wrap_text(draw, text, font, W - 320)
            for line in lines:
                draw.text((160, y), line, fill=(15, 15, 15), font=font)
                y += 74 if is_heading else 68
            y += 70

        draw.line([(160, H - 230), (W - 160, H - 230)], fill=(120, 120, 120), width=2)
        draw.text((160, H - 190), pdata["footer"], fill=(50, 50, 50), font=f_ftr)
        draw.text((W - 420, H - 190), pdata["page_num"], fill=(50, 50, 50), font=f_ftr)

        tmp_png = out_path.replace(".pdf", f"_p{idx}.png")
        img.save(tmp_png, dpi=(300, 300))

        page = pdf.new_page(width=595, height=842)
        page.insert_image(page.rect, filename=tmp_png)
        os.remove(tmp_png)

    pdf.save(out_path)
    pdf.close()
    print(f"Created scanned image-only PDF ({len(PAGES)} pages): {out_path}")


if __name__ == "__main__":
    create_scanned_pdf()
