# BDC Prediction Challenge — SATria Data 2026
# R Shiny Application (Deployment-ready for Posit Connect Cloud)

library(shiny)
library(bslib)
library(DBI)
library(RSQLite)
library(dplyr)
library(DT)
library(jsonlite)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PRIVATE_DIR <- file.path(getwd(), "private")
if (!dir.exists(PRIVATE_DIR)) {
  dir.create(PRIVATE_DIR, recursive = TRUE, showWarnings = FALSE)
}

GROUND_TRUTH_PATH <- file.path(PRIVATE_DIR, "submission_BDC True Score.csv")
DB_PATH <- file.path(PRIVATE_DIR, "bdc_challenge.db")
EXPECTED_ROWS <- 1458L
VALID_LABELS <- c(0L, 1L, 2L)

# Password admin diambil dari Environment Variable ADMIN_PASSWORD (diset di Posit Connect Cloud)
# Jika belum diset, gunakan default sementara (WAJIB diganti saat deployment!)
ADMIN_PASSWORD <- Sys.getenv("ADMIN_PASSWORD", unset = "SATriaAdmin2026!")

# ---------------------------------------------------------------------------
# Database Helpers (SQLite — Persistent)
# ---------------------------------------------------------------------------
get_db <- function() {
  dbConnect(RSQLite::SQLite(), DB_PATH)
}

init_db <- function() {
  con <- get_db()
  on.exit(dbDisconnect(con), add = TRUE)

  dbExecute(con, "
    CREATE TABLE IF NOT EXISTS submissions (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      team_name TEXT NOT NULL,
      accuracy REAL NOT NULL,
      macro_precision REAL NOT NULL,
      macro_recall REAL NOT NULL,
      macro_f1 REAL NOT NULL,
      per_class_json TEXT NOT NULL,
      confusion_matrix_json TEXT NOT NULL,
      correct_predictions INTEGER NOT NULL,
      incorrect_predictions INTEGER NOT NULL,
      total_observations INTEGER NOT NULL,
      filename TEXT,
      submitted_at TEXT NOT NULL
    )
  ")

  dbExecute(con, "
    CREATE TABLE IF NOT EXISTS settings (
      key TEXT PRIMARY KEY,
      value TEXT NOT NULL
    )
  ")

  dbExecute(con, "INSERT OR IGNORE INTO settings (key, value) VALUES ('competition_active', 'true')")
  dbExecute(con, "INSERT OR IGNORE INTO settings (key, value) VALUES ('max_submissions_per_team', '0')")
}

get_setting <- function(key, default = "") {
  con <- get_db()
  on.exit(dbDisconnect(con), add = TRUE)
  res <- dbGetQuery(con, "SELECT value FROM settings WHERE key = ?", params = list(key))
  if (nrow(res) == 0) return(default)
  as.character(res$value[1])
}

set_setting <- function(key, value) {
  con <- get_db()
  on.exit(dbDisconnect(con), add = TRUE)
  dbExecute(con, "INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", params = list(key, as.character(value)))
}

init_db()

# ---------------------------------------------------------------------------
# Ground Truth Loader (Strictly Private)
# ---------------------------------------------------------------------------
load_ground_truth <- function() {
  if (!file.exists(GROUND_TRUTH_PATH)) return(NULL)
  df <- tryCatch(
    read.csv(GROUND_TRUTH_PATH, stringsAsFactors = FALSE, check.names = FALSE),
    error = function(e) NULL
  )
  if (is.null(df)) return(NULL)
  names(df) <- trimws(names(df))
  if (!identical(names(df), c("id", "predicted"))) return(NULL)
  if (nrow(df) != EXPECTED_ROWS) return(NULL)
  df$id <- as.integer(df$id)
  df$predicted <- as.integer(df$predicted)
  df <- df[order(df$id), ]
  rownames(df) <- NULL
  df
}

# ---------------------------------------------------------------------------
# Validation & Evaluation Engine (Equivalent to scikit-learn)
# ---------------------------------------------------------------------------
validate_and_evaluate <- function(file_path, gt_df) {
  sub_df <- tryCatch(
    read.csv(file_path, stringsAsFactors = FALSE, check.names = FALSE, na.strings = c("", "NA", "NaN", "null", "NULL")),
    error = function(e) NULL
  )
  if (is.null(sub_df)) {
    return(list(ok = FALSE, error = "File CSV tidak dapat dibaca. Pastikan file berformat UTF-8 CSV yang valid."))
  }

  names(sub_df) <- trimws(names(sub_df))
  if (!identical(names(sub_df), c("id", "predicted"))) {
    return(list(ok = FALSE, error = "Kolom tidak valid. CSV harus memiliki tepat 2 kolom bernama: id,predicted"))
  }

  if (anyNA(sub_df$id) || anyNA(sub_df$predicted)) {
    return(list(ok = FALSE, error = "File prediksi mengandung nilai kosong (missing values)."))
  }

  if (nrow(sub_df) != EXPECTED_ROWS) {
    return(list(ok = FALSE, error = sprintf("Jumlah baris tidak valid. Harus tepat %d baris, ditemukan %d baris.", EXPECTED_ROWS, nrow(sub_df))))
  }

  # Validate integer values
  id_num <- suppressWarnings(as.numeric(sub_df$id))
  pred_num <- suppressWarnings(as.numeric(sub_df$predicted))

  if (anyNA(id_num) || any(id_num != floor(id_num))) {
    return(list(ok = FALSE, error = "Kolom 'id' harus berisi bilangan bulat (integer)."))
  }
  if (anyNA(pred_num) || any(pred_num != floor(pred_num))) {
    return(list(ok = FALSE, error = "Kolom 'predicted' harus berisi bilangan bulat (integer)."))
  }

  sub_df$id <- as.integer(id_num)
  sub_df$predicted <- as.integer(pred_num)

  if (any(duplicated(sub_df$id))) {
    dup_n <- sum(duplicated(sub_df$id))
    return(list(ok = FALSE, error = sprintf("Ditemukan ID duplikat (%d baris duplikat). Semua ID harus unik.", dup_n)))
  }

  invalid_labels <- setdiff(unique(sub_df$predicted), VALID_LABELS)
  if (length(invalid_labels) > 0) {
    return(list(
      ok = FALSE,
      error = sprintf("Label prediksi tidak valid: %s. Hanya 0, 1, dan 2 yang diizinkan.", paste(sort(invalid_labels), collapse = ", "))
    ))
  }

  gt_ids <- sort(gt_df$id)
  sub_ids <- sort(sub_df$id)
  if (!identical(gt_ids, sub_ids)) {
    missing_n <- length(setdiff(gt_ids, sub_ids))
    extra_n <- length(setdiff(sub_ids, gt_ids))
    return(list(
      ok = FALSE,
      error = sprintf("ID tidak sesuai dengan ground truth (kurang: %d, berlebih: %d). Rentang ID wajib 1 sampai %d.", missing_n, extra_n, EXPECTED_ROWS)
    ))
  }

  # Align by ID (row order may differ)
  merged <- merge(
    data.frame(id = gt_df$id, y_true = gt_df$predicted),
    data.frame(id = sub_df$id, y_pred = sub_df$predicted),
    by = "id",
    all = FALSE
  )

  y_true <- factor(merged$y_true, levels = VALID_LABELS)
  y_pred <- factor(merged$y_pred, levels = VALID_LABELS)

  # 3x3 Confusion Matrix (Rows = Actual, Cols = Predicted)
  cm_table <- table(Actual = y_true, Predicted = y_pred)
  cm_mat <- matrix(as.integer(cm_table), nrow = 3, ncol = 3, byrow = FALSE)

  total <- nrow(merged)
  correct <- sum(diag(cm_mat))
  incorrect <- total - correct
  accuracy <- (correct / total) * 100

  precision <- numeric(3)
  recall <- numeric(3)
  f1 <- numeric(3)

  for (i in 1:3) {
    tp <- cm_mat[i, i]
    fp <- sum(cm_mat[, i]) - tp
    fn <- sum(cm_mat[i, ]) - tp
    precision[i] <- if ((tp + fp) > 0) tp / (tp + fp) else 0
    recall[i] <- if ((tp + fn) > 0) tp / (tp + fn) else 0
    f1[i] <- if ((precision[i] + recall[i]) > 0) 2 * precision[i] * recall[i] / (precision[i] + recall[i]) else 0
  }

  macro_precision <- mean(precision) * 100
  macro_recall <- mean(recall) * 100
  macro_f1 <- mean(f1) * 100

  per_class <- list(
    "0" = list(precision = round(precision[1] * 100, 2), recall = round(recall[1] * 100, 2), f1 = round(f1[1] * 100, 2)),
    "1" = list(precision = round(precision[2] * 100, 2), recall = round(recall[2] * 100, 2), f1 = round(f1[2] * 100, 2)),
    "2" = list(precision = round(precision[3] * 100, 2), recall = round(recall[3] * 100, 2), f1 = round(f1[3] * 100, 2))
  )

  list(
    ok = TRUE,
    metrics = list(
      accuracy = round(accuracy, 2),
      macro_precision = round(macro_precision, 2),
      macro_recall = round(macro_recall, 2),
      macro_f1 = round(macro_f1, 2),
      per_class = per_class,
      confusion_matrix = cm_mat,
      correct_predictions = as.integer(correct),
      incorrect_predictions = as.integer(incorrect),
      total_observations = as.integer(total)
    )
  )
}

# ---------------------------------------------------------------------------
# UI (Kaggle-Inspired: Pure White, Light Blue & Navy)
# ---------------------------------------------------------------------------
ui <- page_navbar(
  title = tags$span(
    tags$span("BDC", style = "background:#0095d9;color:#fff;padding:4px 8px;border-radius:6px;font-weight:800;margin-right:8px;font-size:0.85rem;"),
    tags$strong("BDC Prediction Challenge", style = "color:#0f2b46;")
  ),
  window_title = "BDC Prediction Challenge | SATria Data 2026",
  theme = bs_theme(
    version = 5,
    bg = "#f6f8fb",
    fg = "#1b2430",
    primary = "#0095d9",
    secondary = "#0f2b46",
    base_font = font_google("Inter")
  ),
  header = tags$head(
    tags$style(HTML("
      .navbar { background-color: #ffffff !important; border-bottom: 1px solid #e2e8f0; }
      .hero-box {
        background: linear-gradient(135deg, #0f2b46 0%, #163e63 100%);
        color: #ffffff; padding: 2.5rem; border-radius: 16px;
        margin-bottom: 1.5rem; box-shadow: 0 8px 24px rgba(15,43,70,0.08);
      }
      .hero-box h1 { font-weight: 800; font-size: 2.2rem; margin: 0.5rem 0; color: #ffffff; }
      .hero-sub { color: #93c5fd; font-weight: 600; font-size: 0.9rem; }
      .hero-desc { color: #dbeafe; max-width: 720px; line-height: 1.6; }
      .status-open {
        display:inline-block; background:#14b8a6; color:#fff; font-size:0.75rem;
        font-weight:700; padding:4px 10px; border-radius:99px; text-transform:uppercase; margin-right:8px;
      }
      .status-closed {
        display:inline-block; background:#ef4444; color:#fff; font-size:0.75rem;
        font-weight:700; padding:4px 10px; border-radius:99px; text-transform:uppercase; margin-right:8px;
      }
      .kpi-card {
        background:#ffffff; border:1px solid #e2e8f0; border-top:4px solid #0095d9;
        border-radius:12px; padding:1.25rem; text-align:center;
        box-shadow: 0 4px 14px rgba(15,43,70,0.05); margin-bottom:1rem;
      }
      .kpi-label { font-size:0.85rem; color:#64748b; font-weight:500; }
      .kpi-value { font-size:2rem; font-weight:800; color:#0f2b46; margin-top:0.25rem; }
      .panel-card {
        background:#ffffff; border:1px solid #e2e8f0; border-radius:14px;
        padding:1.75rem; box-shadow: 0 4px 14px rgba(15,43,70,0.05); margin-bottom:1.25rem;
      }
      .cm-table { width:100%; border-collapse:collapse; text-align:center; margin-top:0.5rem; }
      .cm-table th, .cm-table td { border:1px solid #e2e8f0; padding:10px; font-size:0.95rem; }
      .cm-table th { background:#f8fafc; color:#0f2b46; font-weight:700; }
      .cm-diag { background:#e0f2fe; font-weight:800; color:#0f2b46; }
    "))
  ),

  # PAGE 1: HOME
  nav_panel(
    "Home",
    div(
      class = "container py-3",
      uiOutput("hero_section"),
      fluidRow(
        column(4, uiOutput("kpi_total_subs")),
        column(4, uiOutput("kpi_total_teams")),
        column(4, div(class = "kpi-card", div(class = "kpi-label", "Evaluation Dataset"), div(class = "kpi-value", "1,458")))
      ),
      div(
        class = "panel-card",
        h4("How It Works", style = "color:#0f2b46;font-weight:700;"),
        fluidRow(
          column(4, div(class = "p-3 bg-light rounded border", strong("1. Enter Team Name"), p(class = "text-muted mb-0 mt-1", "Gunakan nama tim resmi kompetisi Anda."))),
          column(4, div(class = "p-3 bg-light rounded border", strong("2. Upload Prediction CSV"), p(class = "text-muted mb-0 mt-1", "Kolom wajib: id,predicted (1.458 baris, label 0, 1, 2)."))),
          column(4, div(class = "p-3 bg-light rounded border", strong("3. Get Instant Score"), p(class = "text-muted mb-0 mt-1", "Lihat Accuracy, Macro F1, Confusion Matrix, dan peringkat.")))
        )
      )
    )
  ),

  # PAGE 2: SUBMIT PREDICTION
  nav_panel(
    "Submit Prediction",
    div(
      class = "container py-3",
      div(
        class = "panel-card",
        style = "max-width:650px;margin:0 auto;",
        h3("Submit Prediction", style = "color:#0f2b46;font-weight:800;"),
        p(class = "text-muted", "Unggah file prediksi CSV tim Anda untuk evaluasi otomatis terhadap ground truth privat."),
        uiOutput("submit_status_notice"),
        textInput("team_name", "TEAM NAME", placeholder = "Enter your team name", width = "100%"),
        fileInput("pred_file", "PREDICTION CSV (max 2 MB)", accept = c(".csv", "text/csv"), width = "100%"),
        actionButton("submit_btn", "Submit Prediction", class = "btn-primary btn-lg w-100 mt-2"),
        uiOutput("submit_feedback")
      ),
      uiOutput("result_panel")
    )
  ),

  # PAGE 3: LEADERBOARD
  nav_panel(
    "Leaderboard",
    div(
      class = "container py-3",
      div(
        class = "d-flex justify-content-between align-items-center mb-3 flex-wrap gap-2",
        div(
          h3("Competition Leaderboard", style = "color:#0f2b46;font-weight:800;margin-bottom:2px;"),
          p(class = "text-muted mb-0", "Menampilkan skor terbaik setiap tim. Diurutkan berdasarkan Accuracy, lalu Macro F1-Score.")
        ),
        actionButton("refresh_lb", "Refresh", class = "btn-outline-primary")
      ),
      div(class = "panel-card", DTOutput("leaderboard_table"))
    )
  ),

  # PAGE 4: ABOUT
  nav_panel(
    "About",
    div(
      class = "container py-3",
      div(
        class = "panel-card",
        h3("About BDC Prediction Challenge", style = "color:#0f2b46;font-weight:800;"),
        p("Platform evaluasi otomatis resmi untuk ", strong("SATria Data 2026"), ". Seluruh penilaian dilakukan di server menggunakan ground truth privat berisi 1.458 observasi."),
        h5("Persyaratan Format CSV", style = "color:#0f2b46;font-weight:700;margin-top:1.25rem;"),
        tags$ul(
          tags$li("Harus memiliki tepat dua kolom: ", tags$code("id"), " dan ", tags$code("predicted"), "."),
          tags$li("Jumlah observasi wajib tepat ", strong("1.458 baris"), " dengan ID unik ", tags$code("1"), " sampai ", tags$code("1458"), "."),
          tags$li("Nilai label prediksi hanya boleh ", tags$code("0"), ", ", tags$code("1"), ", atau ", tags$code("2"), " tanpa missing values."),
          tags$li("Urutan baris boleh berbeda karena pencocokan dilakukan berdasarkan ", tags$code("id"), ".")
        )
      )
    )
  ),

  # PAGE 5: ADMIN DASHBOARD
  nav_panel(
    "Admin Dashboard",
    div(
      class = "container py-3",
      uiOutput("admin_ui")
    )
  )
)

# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------
server <- function(input, output, session) {
  rv <- reactiveValues(
    refresh_tick = 0,
    last_result = NULL,
    last_error = NULL,
    admin_auth = FALSE
  )

  # Reactive DB reader for submissions
  all_submissions_df <- reactive({
    rv$refresh_tick
    con <- get_db()
    on.exit(dbDisconnect(con), add = TRUE)
    dbGetQuery(con, "
      SELECT id, team_name, accuracy, macro_precision, macro_recall, macro_f1,
             correct_predictions, incorrect_predictions, total_observations, filename, submitted_at
      FROM submissions
      ORDER BY submitted_at DESC
    ")
  })

  # HOME: Hero & KPIs
  output$hero_section <- renderUI({
    rv$refresh_tick
    active <- get_setting("competition_active", "true") == "true"
    badge <- if (active) {
      tags$span(class = "status-open", "Competition Open")
    } else {
      tags$span(class = "status-closed", "Competition Closed")
    }
    div(
      class = "hero-box",
      div(badge, tags$span(class = "hero-sub", "SATria Data 2026 | Prediction Evaluation Platform")),
      h1("BDC Prediction Challenge"),
      p(class = "hero-desc", "Unggah hasil prediksi machine learning tim Anda dalam format CSV dan dapatkan skor evaluasi instan terhadap ground truth privat. Peringkat diperbarui otomatis berdasarkan Accuracy dan Macro F1-Score.")
    )
  })

  output$kpi_total_subs <- renderUI({
    df <- all_submissions_df()
    div(class = "kpi-card", div(class = "kpi-label", "Total Submissions"), div(class = "kpi-value", nrow(df)))
  })

  output$kpi_total_teams <- renderUI({
    df <- all_submissions_df()
    n_teams <- if (nrow(df) == 0) 0L else length(unique(tolower(trimws(df$team_name))))
    div(class = "kpi-card", div(class = "kpi-label", "Participating Teams"), div(class = "kpi-value", n_teams))
  })

  # SUBMIT: Notice if ground truth missing or closed
  output$submit_status_notice <- renderUI({
    rv$refresh_tick
    if (is.null(load_ground_truth())) {
      return(div(class = "alert alert-warning mt-2", "Ground truth belum diunggah. Admin: silakan buka tab Admin Dashboard untuk mengunggah file submission_BDC True Score.csv secara privat."))
    }
    if (get_setting("competition_active", "true") != "true") {
      return(div(class = "alert alert-danger mt-2", "Kompetisi saat ini sedang ditutup untuk submission baru."))
    }
    NULL
  })

  # SUBMIT: Action
  observeEvent(input$submit_btn, {
    rv$last_error <- NULL
    rv$last_result <- NULL

    gt_df <- load_ground_truth()
    if (is.null(gt_df)) {
      rv$last_error <- "Ground truth belum dikonfigurasi oleh Administrator."
      return()
    }
    if (get_setting("competition_active", "true") != "true") {
      rv$last_error <- "Kompetisi sedang ditutup untuk submission baru."
      return()
    }

    clean_team <- trimws(gsub("\\s+", " ", input$team_name))
    if (nchar(clean_team) < 2 || nchar(clean_team) > 60) {
      rv$last_error <- "Nama tim harus terdiri dari 2 sampai 60 karakter."
      return()
    }

    if (is.null(input$pred_file)) {
      rv$last_error <- "Silakan pilih file CSV prediksi terlebih dahulu."
      return()
    }

    if (!grepl("\\.csv$", tolower(input$pred_file$name))) {
      rv$last_error <- "Hanya file berekstensi .csv yang diperbolehkan."
      return()
    }

    if (input$pred_file$size > 2 * 1024 * 1024) {
      rv$last_error <- "Ukuran file melebihi batas maksimal 2 MB."
      return()
    }

    max_limit <- as.integer(get_setting("max_submissions_per_team", "0"))
    if (max_limit > 0) {
      con <- get_db()
      cnt <- dbGetQuery(con, "SELECT COUNT(*) AS n FROM submissions WHERE LOWER(TRIM(team_name)) = LOWER(?)", params = list(clean_team))$n[1]
      dbDisconnect(con)
      if (cnt >= max_limit) {
        rv$last_error <- sprintf("Tim '%s' telah mencapai batas maksimal submission (%d kali).", clean_team, max_limit)
        return()
      }
    }

    eval_res <- validate_and_evaluate(input$pred_file$datapath, gt_df)
    if (!eval_res$ok) {
      rv$last_error <- eval_res$error
      return()
    }

    m <- eval_res$metrics
    ts <- format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC")

    con <- get_db()
    dbExecute(con, "
      INSERT INTO submissions (
        team_name, accuracy, macro_precision, macro_recall, macro_f1,
        per_class_json, confusion_matrix_json,
        correct_predictions, incorrect_predictions, total_observations,
        filename, submitted_at
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ", params = list(
      clean_team, m$accuracy, m$macro_precision, m$macro_recall, m$macro_f1,
      toJSON(m$per_class, auto_unbox = TRUE),
      toJSON(m$confusion_matrix, auto_unbox = TRUE),
      m$correct_predictions, m$incorrect_predictions, m$total_observations,
      input$pred_file$name, ts
    ))
    dbDisconnect(con)

    m$team_name <- clean_team
    m$submitted_at <- ts
    rv$last_result <- m
    rv$refresh_tick <- rv$refresh_tick + 1
  })

  output$submit_feedback <- renderUI({
    if (!is.null(rv$last_error)) {
      return(div(class = "alert alert-danger mt-3 mb-0", strong("Submission Ditolak: "), rv$last_error))
    }
    if (!is.null(rv$last_result)) {
      return(div(class = "alert alert-success mt-3 mb-0", strong("Berhasil! "), sprintf("Prediksi tim %s telah dievaluasi dan masuk ke Leaderboard.", rv$last_result$team_name)))
    }
    NULL
  })

  # RESULT PANEL
  output$result_panel <- renderUI({
    res <- rv$last_result
    if (is.null(res)) return(NULL)
    cm <- res$confusion_matrix
    pc <- res$per_class

    div(
      class = "panel-card mt-4",
      style = "max-width:920px;margin:0 auto;",
      h4(sprintf("Evaluation Result — %s", res$team_name), style = "color:#0f2b46;font-weight:800;"),
      fluidRow(
        column(3, div(class = "kpi-card", div(class = "kpi-label", "Accuracy"), div(class = "kpi-value", sprintf("%.2f%%", res$accuracy)))),
        column(3, div(class = "kpi-card", div(class = "kpi-label", "Macro Precision"), div(class = "kpi-value", sprintf("%.2f%%", res$macro_precision)))),
        column(3, div(class = "kpi-card", div(class = "kpi-label", "Macro Recall"), div(class = "kpi-value", sprintf("%.2f%%", res$macro_recall)))),
        column(3, div(class = "kpi-card", div(class = "kpi-label", "Macro F1-Score"), div(class = "kpi-value", sprintf("%.2f%%", res$macro_f1))))
      ),
      div(
        class = "alert alert-info text-center",
        sprintf("Correct: %s  |  Incorrect: %s  |  Total Observations: %s",
                format(res$correct_predictions, big.mark = ","),
                format(res$incorrect_predictions, big.mark = ","),
                format(res$total_observations, big.mark = ","))
      ),
      fluidRow(
        column(
          6,
          h5("Per-Class Metrics", style = "color:#0f2b46;font-weight:700;"),
          tags$table(
            class = "cm-table",
            tags$thead(tags$tr(tags$th("Class"), tags$th("Precision"), tags$th("Recall"), tags$th("F1-Score"))),
            tags$tbody(
              tags$tr(tags$th("Class 0"), tags$td(sprintf("%.2f%%", pc[["0"]]$precision)), tags$td(sprintf("%.2f%%", pc[["0"]]$recall)), tags$td(sprintf("%.2f%%", pc[["0"]]$f1))),
              tags$tr(tags$th("Class 1"), tags$td(sprintf("%.2f%%", pc[["1"]]$precision)), tags$td(sprintf("%.2f%%", pc[["1"]]$recall)), tags$td(sprintf("%.2f%%", pc[["1"]]$f1))),
              tags$tr(tags$th("Class 2"), tags$td(sprintf("%.2f%%", pc[["2"]]$precision)), tags$td(sprintf("%.2f%%", pc[["2"]]$recall)), tags$td(sprintf("%.2f%%", pc[["2"]]$f1)))
            )
          )
        ),
        column(
          6,
          h5("Confusion Matrix (3 x 3)", style = "color:#0f2b46;font-weight:700;"),
          tags$table(
            class = "cm-table",
            tags$thead(tags$tr(tags$th(""), tags$th("Pred 0"), tags$th("Pred 1"), tags$th("Pred 2"))),
            tags$tbody(
              tags$tr(tags$th("Actual 0"), tags$td(class = "cm-diag", cm[1, 1]), tags$td(cm[1, 2]), tags$td(cm[1, 3])),
              tags$tr(tags$th("Actual 1"), tags$td(cm[2, 1]), tags$td(class = "cm-diag", cm[2, 2]), tags$td(cm[2, 3])),
              tags$tr(tags$th("Actual 2"), tags$td(cm[3, 1]), tags$td(cm[3, 2]), tags$td(class = "cm-diag", cm[3, 3]))
            )
          )
        )
      )
    )
  })

  # LEADERBOARD
  observeEvent(input$refresh_lb, {
    rv$refresh_tick <- rv$refresh_tick + 1
  })

  output$leaderboard_table <- renderDT({
    df <- all_submissions_df()
    if (nrow(df) == 0) {
      return(datatable(data.frame(Message = "Belum ada submission yang valid."), rownames = FALSE, options = list(dom = "t")))
    }

    lb <- df %>%
      mutate(team_key = tolower(trimws(team_name))) %>%
      arrange(desc(accuracy), desc(macro_f1), submitted_at) %>%
      group_by(team_key) %>%
      slice(1) %>%
      ungroup() %>%
      arrange(desc(accuracy), desc(macro_f1), submitted_at) %>%
      mutate(
        Rank = paste0("#", row_number()),
        `Team Name` = team_name,
        Accuracy = sprintf("%.2f%%", accuracy),
        `Macro F1` = sprintf("%.2f%%", macro_f1),
        `Submission Time (UTC)` = gsub("T|Z", " ", submitted_at)
      ) %>%
      select(Rank, `Team Name`, Accuracy, `Macro F1`, `Submission Time (UTC)`)

    datatable(lb, rownames = FALSE, options = list(pageLength = 25, dom = "frtip"))
  })

  # ADMIN DASHBOARD
  output$admin_ui <- renderUI({
    rv$refresh_tick
    if (!rv$admin_auth) {
      return(div(
        class = "panel-card",
        style = "max-width:460px;margin:0 auto;",
        h3("Administrator Login", style = "color:#0f2b46;font-weight:800;"),
        p(class = "text-muted", "Halaman ini hanya untuk panitia kompetisi."),
        passwordInput("admin_pwd", "ADMIN PASSWORD", width = "100%"),
        actionButton("admin_login_btn", "Sign In", class = "btn-primary w-100 mt-2")
      ))
    }

    gt_status <- if (!is.null(load_ground_truth())) "Ready (1,458 rows)" else "Belum diunggah"
    is_open <- get_setting("competition_active", "true") == "true"
    max_lim <- as.integer(get_setting("max_submissions_per_team", "0"))

    tagList(
      div(
        class = "d-flex justify-content-between align-items-center mb-3",
        h3("Admin Dashboard", style = "color:#0f2b46;font-weight:800;margin:0;"),
        actionButton("admin_logout_btn", "Logout", class = "btn-outline-secondary")
      ),
      div(
        class = "panel-card",
        h5("1. Upload Ground Truth Privat", style = "color:#0f2b46;font-weight:700;"),
        p("Status Ground Truth saat ini: ", tags$code(gt_status)),
        fileInput("gt_file", "Pilih file submission_BDC True Score.csv (1.458 baris)", accept = c(".csv", "text/csv")),
        actionButton("save_gt_btn", "Save Ground Truth Securely", class = "btn-primary")
      ),
      div(
        class = "panel-card",
        h5("2. Pengaturan Kompetisi", style = "color:#0f2b46;font-weight:700;"),
        checkboxInput("set_open", "Buka Kompetisi untuk Submission", value = is_open),
        numericInput("set_max_subs", "Batas Maksimal Submission per Tim (0 = tanpa batas)", value = max_lim, min = 0, step = 1),
        actionButton("save_settings_btn", "Save Settings", class = "btn-primary")
      ),
      div(
        class = "panel-card",
        div(
          class = "d-flex justify-content-between align-items-center mb-2 flex-wrap gap-2",
          h5("3. Semua Submission", style = "color:#0f2b46;font-weight:700;margin:0;"),
          downloadButton("export_csv_btn", "Export to CSV", class = "btn-outline-primary")
        ),
        DTOutput("admin_subs_table"),
        div(
          class = "d-flex align-items-end gap-2 mt-3",
          numericInput("delete_sub_id", "Hapus Submission berdasarkan ID:", value = 1, min = 1, step = 1),
          actionButton("delete_sub_btn", "Delete Submission", class = "btn-danger mb-3")
        )
      )
    )
  })

  observeEvent(input$admin_login_btn, {
    if (identical(input$admin_pwd, ADMIN_PASSWORD)) {
      rv$admin_auth <- TRUE
      showNotification("Login admin berhasil.", type = "message")
    } else {
      showNotification("Password admin salah!", type = "error")
    }
  })

  observeEvent(input$admin_logout_btn, {
    rv$admin_auth <- FALSE
  })

  observeEvent(input$save_gt_btn, {
    req(rv$admin_auth)
    if (is.null(input$gt_file)) {
      showNotification("Pilih file ground truth terlebih dahulu.", type = "error")
      return()
    }
    tmp <- tryCatch(read.csv(input$gt_file$datapath, stringsAsFactors = FALSE, check.names = FALSE), error = function(e) NULL)
    if (is.null(tmp)) {
      showNotification("Gagal membaca file CSV ground truth.", type = "error")
      return()
    }
    names(tmp) <- trimws(names(tmp))
    if (!identical(names(tmp), c("id", "predicted")) || nrow(tmp) != EXPECTED_ROWS) {
      showNotification(sprintf("Ground truth harus memiliki kolom id,predicted dan tepat %d baris.", EXPECTED_ROWS), type = "error")
      return()
    }
    write.csv(tmp, GROUND_TRUTH_PATH, row.names = FALSE)
    rv$refresh_tick <- rv$refresh_tick + 1
    showNotification("Ground truth berhasil disimpan secara privat!", type = "message")
  })

  observeEvent(input$save_settings_btn, {
    req(rv$admin_auth)
    set_setting("competition_active", if (isTRUE(input$set_open)) "true" else "false")
    set_setting("max_submissions_per_team", as.integer(max(0, input$set_max_subs)))
    rv$refresh_tick <- rv$refresh_tick + 1
    showNotification("Pengaturan kompetisi disimpan.", type = "message")
  })

  output$admin_subs_table <- renderDT({
    req(rv$admin_auth)
    df <- all_submissions_df()
    if (nrow(df) == 0) {
      return(datatable(data.frame(Message = "Belum ada submission."), rownames = FALSE, options = list(dom = "t")))
    }
    datatable(df, rownames = FALSE, options = list(pageLength = 10, scrollX = TRUE))
  })

  output$export_csv_btn <- downloadHandler(
    filename = function() "bdc_submissions_export.csv",
    content = function(file) {
      req(rv$admin_auth)
      write.csv(all_submissions_df(), file, row.names = FALSE)
    }
  )

  observeEvent(input$delete_sub_btn, {
    req(rv$admin_auth)
    del_id <- as.integer(input$delete_sub_id)
    con <- get_db()
    rows_affected <- dbExecute(con, "DELETE FROM submissions WHERE id = ?", params = list(del_id))
    dbDisconnect(con)
    if (rows_affected > 0) {
      rv$refresh_tick <- rv$refresh_tick + 1
      showNotification(sprintf("Submission ID #%d berhasil dihapus.", del_id), type = "message")
    } else {
      showNotification("ID submission tidak ditemukan.", type = "warning")
    }
  })
}

shinyApp(ui = ui, server = server)
