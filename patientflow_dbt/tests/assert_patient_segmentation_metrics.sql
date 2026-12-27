SELECT *
FROM {{ ref('mart_patient_segmentation') }}

WHERE total_appointments <= 0

   OR total_no_shows < 0

   OR total_attended < 0

   OR total_no_shows + total_attended
      <> total_appointments

   OR no_show_rate_pct < 0

   OR no_show_rate_pct > 100

   OR no_show_rate_pct <>
      ROUND(
          100.0 * total_no_shows
          / NULLIF(total_appointments, 0),
          2
      )

   OR avg_waiting_days < 0

   OR first_appointment_date
      > last_appointment_date