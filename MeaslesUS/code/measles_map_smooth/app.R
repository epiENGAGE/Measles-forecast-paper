# Original working Measles Emergence Risk / Risk map, extended to saved SA forecasts.
# Preserves the original OpenStreetMap.Mapnik basemap, polygons, risk colors,
# map modes, weekly date slider, sidebar/card layout and Leaflet updates.
# Read-only: no Python runs, model fitting, original surveillance files, or other tabs.

suppressPackageStartupMessages({
  library(shiny)
  library(bslib)
  library(leaflet)
  library(sf)
  library(DBI)
  library(RSQLite)
  library(htmlwidgets)
})

# Shiny::runApp() uses this app folder as the working directory.
# Locate the already-compiled SQLite on this computer; never rebuild it.
app_dir <- normalizePath(getwd(), winslash = '/', mustWork = TRUE)
first_existing <- function(paths) {
  paths <- unique(paths[!is.na(paths) & nzchar(paths)])
  matches <- paths[file.exists(paths)]
  if (length(matches)) normalizePath(matches[[1]], winslash='/', mustWork=TRUE) else ''
}

known_db <- 'C:/Users/nj7786/Downloads/MeaslesUS/code/data/map_results.sqlite'
map_db <- first_existing(c(
  Sys.getenv('MEASLES_MAP_DB', unset=''),
  file.path(app_dir, 'data', 'map_results.sqlite'),
  file.path(app_dir, '..', 'data', 'map_results.sqlite'),
  file.path(app_dir, '..', 'code', 'data', 'map_results.sqlite'),
  known_db
))
if (!nzchar(map_db)) stop(paste0(
  'Compiled SQLite database not found. The database already exists at ', known_db,
  ' on your computer. If it has moved, run: ',
  'Sys.setenv(MEASLES_MAP_DB="C:/path/to/map_results.sqlite") before shiny::runApp().'
))

shape_path <- first_existing(c(
  Sys.getenv('MEASLES_MAP_GEOJSON', unset=''),
  file.path(app_dir, 'data', 'counties.geojson'),
  file.path(dirname(map_db), 'counties.geojson')
))
if (!nzchar(shape_path)) stop('Missing data/counties.geojson beside this app.R')

con <- DBI::dbConnect(RSQLite::SQLite(), dbname=map_db, flags=RSQLite::SQLITE_RO)
shiny::onStop(function() try(DBI::dbDisconnect(con), silent=TRUE))
runs <- DBI::dbGetQuery(con, paste(
  'SELECT run_id, dataset, forecast_week_end, last_completed_week_end,',
  'snapshot_timestamp, commit_hash, refit_schedule, reentry_rule, allocation, county_count',
  'FROM runs ORDER BY forecast_week_end, snapshot_timestamp, run_id'
))
if (!nrow(runs)) stop('The compiled database contains no saved forecast maps.')
if (!all(!is.na(as.Date(runs$forecast_week_end)))) stop('Database has invalid forecast-week dates.')

# This is the SAME nationwide GeoJSON used by the original working app.
county_shapes <- sf::st_read(shape_path, quiet=TRUE)
if ('id' %in% names(county_shapes)) {
  county_shapes$fips <- as.character(county_shapes$id)
} else if ('GEO_ID' %in% names(county_shapes)) {
  county_shapes$fips <- sub('^.*US', '', as.character(county_shapes$GEO_ID))
} else {
  stop('County GeoJSON is missing its FIPS identifier (id or GEO_ID).')
}
county_shapes$fips <- sprintf('%05d', suppressWarnings(as.integer(county_shapes$fips)))
if (anyNA(county_shapes$fips) || anyDuplicated(county_shapes$fips)) {
  stop('County GeoJSON contains invalid or duplicate county FIPS values.')
}
county_shapes <- sf::st_transform(county_shapes, 4326)
county_names <- if ('NAME' %in% names(county_shapes)) as.character(county_shapes$NAME) else county_shapes$fips

source_labels <- c(
  baseline='Original DG–PCS saved forecasts',
  rolling_sa='Unknown-county allocation sensitivity',
  reentry_2d='Two-dimensional allocation x re-entry sensitivity'
)
schedule_labels <- c(saved='Original saved forecasts', weekly='Every week', four_week='Every four weeks')
rule_labels <- c(A_never='A: No re-entry (first report only)',
                 B_local4='B: 4 local quiet weeks',
                 C_local8='C: 8 local quiet weeks',
                 D_neighborhood4_hops2='D: 4 quiet weeks, 2 adjacency hops')
allocation_labels <- c(observed='Original observed reports', uniform='Uniform',
                       population='Population-weighted', surveillance='Surveillance-informed')
choices_for <- function(keys, labels) {
  keys <- unique(as.character(keys))
  titles <- ifelse(keys %in% names(labels), unname(labels[keys]), keys)
  stats::setNames(keys, titles)
}
datasets <- unique(runs$dataset)
default_dataset <- if ('reentry_2d' %in% datasets) 'reentry_2d' else datasets[[1]]

# Original app's design and map-only panel, with the selectors needed for SA.
app_ui <- page_navbar(
  title='Measles Emergence Risk',
  theme=bs_theme(version=5, bootswatch='flatly', primary='#184d77'),
  header=tags$head(tags$script(src='heatmap-fast.js')), 
  nav_panel('Risk map',
    layout_sidebar(
      sidebar=sidebar(width=340,
        h5('Saved sensitivity analyses'),
        selectInput('dataset', 'Analysis / dataset',
                    choices=choices_for(datasets, source_labels), selected=default_dataset),
        uiOutput('schedule_ui'),
        uiOutput('reentry_ui'),
        uiOutput('allocation_ui'),
        hr(),
        selectInput('metric', 'Map colors', choices=c(
          'Weekly event probability'='probability',
          'Within-week nationwide risk percentile'='percentile',
          'Top 10% of eligible counties nationwide'='top10'
        ), selected='probability'),
        uiOutput('week_ui'),
        strong(textOutput('forecast_date', inline=TRUE)),
        uiOutput('vintage_ui'),
        helpText('Precomputed forecasts only. The national heatmap includes counties outside the original 33-state model-fitting panel.'),
        helpText('Dark gray: no eligibility in the saved scenario. Light gray: no forecast recorded for that county.'),
        downloadButton('download_forecasts', 'Download selected map')
      ),
      card(full_screen=TRUE,
        card_header('One-week-ahead county event risk'),
        leafletOutput('risk_map', height=630),
        card_footer(textOutput('coverage'))
      )
    )
  )
)

server <- function(input, output, session) {
  # Original five-color heatmap palette, unchanged.
  risk_palette <- grDevices::colorRampPalette(
    c('#fff0a6', '#f8c45b', '#ee813f', '#cf3d36', '#822657')
  )(256)

  output$schedule_ui <- renderUI({
    req(input$dataset)
    x <- runs[runs$dataset == input$dataset, , drop=FALSE]
    keys <- unique(x$refit_schedule)
    if (!length(keys)) return(NULL)
    sel <- if ('four_week' %in% keys) 'four_week' else keys[[1]]
    selectInput('schedule', 'Coefficient refitting', choices=choices_for(keys, schedule_labels), selected=sel)
  })

  output$reentry_ui <- renderUI({
    req(input$dataset, input$schedule)
    x <- runs[runs$dataset == input$dataset & runs$refit_schedule == input$schedule, , drop=FALSE]
    keys <- unique(x$reentry_rule)
    if (!length(keys) || (length(keys)==1 && keys[[1]]=='A_never')) return(NULL)
    selectInput('reentry', 'Re-entry rule', choices=choices_for(keys, rule_labels), selected='A_never')
  })

  # For datasets without re-entry alternatives, the effective rule is A_never;
  # it does not rely on a hidden input retaining an old value from another dataset.
  rule_now <- reactive({
    req(input$dataset, input$schedule)
    x <- runs[runs$dataset == input$dataset & runs$refit_schedule == input$schedule, , drop=FALSE]
    keys <- unique(x$reentry_rule)
    req(length(keys)>0)
    if (length(keys)==1) return(keys[[1]])
    req(input$reentry)
    req(input$reentry %in% keys)
    input$reentry
  })

  output$allocation_ui <- renderUI({
    req(input$dataset, input$schedule)
    rule <- rule_now()
    x <- runs[runs$dataset == input$dataset & runs$refit_schedule == input$schedule &
              runs$reentry_rule == rule, , drop=FALSE]
    keys <- unique(x$allocation)
    if (!length(keys)) return(NULL)
    sel <- if ('population' %in% keys) 'population' else keys[[1]]
    selectInput('allocation', 'Unknown-county allocation',
                choices=choices_for(keys, allocation_labels), selected=sel)
  })

  selected_runs <- reactive({
    req(input$dataset, input$schedule, input$allocation)
    rule <- rule_now()
    x <- runs[runs$dataset==input$dataset & runs$refit_schedule==input$schedule &
              runs$reentry_rule==rule & runs$allocation==input$allocation, , drop=FALSE]
    req(nrow(x)>0)
    x[order(x$forecast_week_end, x$snapshot_timestamp, x$run_id), , drop=FALSE]
  })

  available_weeks <- reactive(sort(unique(as.Date(selected_runs()$forecast_week_end))))

  # Same animated DATE slider as the original application.
  # A new date slider is created only when the scenario changes, not on playback.
  output$week_ui <- renderUI({
    dates <- available_weeks()
    req(length(dates)>0)
    old_week <- isolate(input$week)
    old_date <- if (!is.null(old_week)) as.Date(old_week) else as.Date(NA)
    current <- if (!is.na(old_date) && old_date %in% dates) old_date else max(dates)
    if (length(dates)==1) {
      dateInput('week', 'Forecast week ending', value=current, min=dates[[1]], max=dates[[1]])
    } else {
      sliderInput('week', 'Forecast week ending',
                  min=min(dates), max=max(dates), value=current, step=7,
                  timeFormat='%b %d, %Y',
                  animate=animationOptions(interval=1200, loop=FALSE))
    }
  })

  selected_week <- reactive({
    dates <- available_weeks()
    req(input$week)
    target <- as.Date(input$week)
    req(!is.na(target))
    # Avoid an empty heatmap if archived snapshots leave a week with no forecast.
    dates[[which.min(abs(as.numeric(dates-target)))]]
  })

  available_vintages <- reactive({
    x <- selected_runs()
    w <- as.character(selected_week())
    x <- x[x$forecast_week_end == w, , drop=FALSE]
    req(nrow(x)>0)
    x
  })

  output$vintage_ui <- renderUI({
    x <- available_vintages()
    if (nrow(x)==1) return(NULL) # No extra selector if there is one archived snapshot.
    names <- paste(x$snapshot_timestamp, '\u00b7', substr(x$commit_hash,1,12))
    sel <- as.character(tail(x$run_id, 1))
    selectInput('run_id', 'Archived surveillance snapshot',
                choices=stats::setNames(as.character(x$run_id), names), selected=sel)
  })

  selected_meta <- reactive({
    x <- available_vintages()
    if (nrow(x)==1) return(x[1, , drop=FALSE])
    # On animation, the snapshot selector may still contain the previous week's
    # run_id. Use the newest available snapshot immediately, not an empty frame.
    selected_id <- suppressWarnings(as.integer(input$run_id))
    r <- x[x$run_id %in% selected_id, , drop=FALSE]
    if (nrow(r)!=1L) r <- x[nrow(x), , drop=FALSE]
    r
  })

  # Read ONLY the selected compact county payload. Keep recently used weeks
  # in an in-memory cache so reversing/looping playback doesn't hit SQLite again.
  cached_forecasts <- new.env(parent=emptyenv(), hash=TRUE)
  cache_order <- character(0)
  current <- reactive({
    r <- selected_meta()
    key <- as.character(r$run_id[[1]])
    if (exists(key, envir=cached_forecasts, inherits=FALSE)) {
      return(get(key, envir=cached_forecasts, inherits=FALSE))
    }
    payload <- DBI::dbGetQuery(con, 'SELECT payload FROM runs WHERE run_id = ?',
                               params=list(as.integer(r$run_id[[1]])))
    validate(need(nrow(payload)==1, 'Selected map missing from the database.'))
    csv_string <- memDecompress(payload$payload[[1]], type='gzip', asChar=TRUE)
    stream <- textConnection(csv_string)
    on.exit(close(stream), add=TRUE)
    d <- utils::read.csv(stream, colClasses=c(fips='character',p='numeric',
          eligibility='numeric',in_panel='integer'), na.strings=c('','NA'),
          check.names=FALSE, stringsAsFactors=FALSE)
    validate(need(all(c('fips','p','eligibility','in_panel') %in% names(d)),
                  'Unexpected compiled forecast columns.'))
    validate(need(!anyDuplicated(d$fips), 'Duplicated county FIPS in selected map.'))
    validate(need(nrow(d)==r$county_count[[1]], 'Compiled county count does not match metadata.'))
    validate(need(all(is.na(d$p) | (d$p>=0 & d$p<=1)), 'Saved probabilities outside 0-1.'))
    assign(key, d, envir=cached_forecasts)
    cache_order <<- c(cache_order, key)
    if (length(cache_order)>70L) {
      stale <- cache_order[[1]]
      rm(list=stale, envir=cached_forecasts)
      cache_order <<- cache_order[-1]
    }
    d
  })

  # Numeric-only computation: DO NOT duplicate SF geometries or recreate
  # county polygons/tooltip objects on every week. Include ALL nationwide
  # saved counties, irrespective of the training-panel indicator.
  frame <- reactive({
    df <- current()
    at <- match(county_shapes$fips, df$fips)
    has_forecast <- !is.na(at)
    p <- df$p[at]
    elig <- df$eligibility[at]
    eligible <- has_forecast & is.finite(elig) & elig>0 & is.finite(p)
    eligible[is.na(eligible)] <- FALSE
    rank <- rep(NA_integer_, length(p))
    idx <- which(eligible)
    if (length(idx)) {
      sorted <- idx[order(-p[idx], county_shapes$fips[idx])]
      rank[sorted] <- seq_along(sorted)
    }
    n <- length(idx)
    metric <- req(input$metric)
    v <- p
    v[!eligible] <- NA_real_
    if (metric=='percentile') {
      v <- if(n>0) 100*(1-(rank-1)/n) else rep(NA_real_,length(p))
    }
    if (metric=='top10') {
      v <- ifelse(eligible, as.numeric(rank<=ceiling(0.10*n)), NA_real_)
    }
    if (metric=='top10') {
      pal <- colorFactor(c('#e7ecef','#dc6d28'), domain=c('0','1'),
                         na.color='#59616e')
      fill <- pal(as.character(v))
      upper <- 1
    } else if (metric=='percentile') {
      pal <- colorNumeric(risk_palette, domain=c(0,100), na.color='#59616e')
      fill <- pal(v)
      upper <- 100
    } else {
      # Fixed weekly-probability scale: 0% to 10%+. Never autoscale by week.
      # The color is capped at 10%, while hover text and CSV retain the
      # original uncapped forecast probabilities (which may exceed 10%).
      upper <- 0.10
      pal <- colorNumeric(risk_palette, domain=c(0,upper), na.color='#59616e')
      fill <- pal(pmin(v, upper))
    }
    fill[!has_forecast] <- '#e4e7eb'
    fill[has_forecast & !eligible] <- '#59616e'
    status <- as.integer(ifelse(!has_forecast,0L,ifelse(eligible,2L,1L)))
    list(colors=unname(fill), probabilities=unname(p),
         eligibilities=unname(elig), rank=unname(rank),
         status=unname(status), metric=metric, maxValue=unname(upper),
         saved=nrow(df), eligibleCount=n, missingCount=sum(!has_forecast))
  })

  # The geometry and OSM tiles are created ONCE for the entire Shiny session.
  # Each slider change sends only ~3,144 colors and numbers to JavaScript,
  # which calls setStyle() on EXISTING polygons without clearShapes/addPolygons.
  output$risk_map <- renderLeaflet({
    labels <- paste0('<strong>',htmltools::htmlEscape(county_names),
                     '</strong> (FIPS ',county_shapes$fips,')')
    leaflet(data=county_shapes, options=leafletOptions(preferCanvas=TRUE)) |>
      addProviderTiles(providers$OpenStreetMap.Mapnik) |>
      addPolygons(layerId=~fips, weight=0.35, color='#f7f7f7', opacity=0.8,
                  fillColor='#e4e7eb', fillOpacity=0.83,
                  label=lapply(labels,htmltools::HTML),
                  highlightOptions=highlightOptions(weight=2,color='#1e4770',bringToFront=TRUE)) |>
      setView(lng=-97,lat=39,zoom=4) |>
      htmlwidgets::onRender(
        "function(el, x, data) { window.MeaslesFastMap.mount(el.id, this, data); }",
        data=list(fips=county_shapes$fips, names=county_names)
      )
  })

  # The browser holds onto the polygons and changes their fill colors in place.
  # No redraw or re-transmission of any GeoJSON on a date/metric change.
  observeEvent(frame(), {
    session$sendCustomMessage('measles-fast-colors', frame())
  }, ignoreInit=FALSE)

  output$forecast_date <- renderText({
    meta <- selected_meta()
    paste0('Week ending: ', meta$forecast_week_end[[1]],
           ' | Snapshot: ', meta$snapshot_timestamp[[1]])
  })

  output$coverage <- renderText({
    f <- frame()
    paste0(format(f$saved, big.mark=','), ' counties in nationwide saved forecast | ',
           format(f$eligibleCount, big.mark=','), ' eligible in displayed map | ',
           format(f$missingCount, big.mark=','), ' boundaries without forecast | ',
           unname(source_labels[[selected_meta()$dataset[[1]]]]))
  })

  output$download_forecasts <- downloadHandler(
    filename=function() {
      r <- selected_meta()
      paste0('measles_map_',r$dataset[[1]],'_',r$forecast_week_end[[1]],'_run',r$run_id[[1]],'.csv')
    },
    content=function(file) {
      d <- current()
      out <- data.frame(fips=d$fips, forecast_probability=d$p,
                        probability_still_at_risk=d$eligibility)
      utils::write.csv(out, file=file, row.names=FALSE, na='')
    }
  )
}

shinyApp(app_ui, server)
