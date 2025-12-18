################################################################################
# EVAPOTRANSPIRACIÓN REAL (ETR)
# MÉTODO TURC + AJUSTE NDVI
#
# Autor: Jorge Ibares
# Geógrafo Ambiental
# Especialidad: Geoanálisis y Geoestadística Urbana y Ambiental
#
# Fuente: Elaboración propia
# Año: 2025
################################################################################


# ==============================
# 1. LIBRERÍAS
# ==============================
library(terra)
library(mapview)
library(stars)
library(ggplot2)
library(dplyr)
library(caret)
library(hexbin)


# ==============================
# 2. CARGA DE RÁSTERS
# ==============================
temp <- rast("QroTemp_2024-02-03.tif")
prec <- rast("Precipitacion2025.tif")
ndvi <- rast("MSAVI_2025-05-03.tif")


# ==============================
# 3. ALINEACIÓN ESPACIAL
# ==============================
prec <- resample(prec, temp, method = "bilinear")
ndvi <- resample(ndvi, temp, method = "bilinear")


# ==============================
# 4. ETR BASE – MÉTODO TURC
# ==============================
# L = 300 + 25*T + 0.05*T³
L <- 300 + 25 * temp + 0.05 * (temp^3)

# ETR Turc
ETR_Turc <- prec / sqrt(0.9 + (prec^2 / (L^2)))


# ==============================
# 5. NORMALIZACIÓN NDVI (0–1)
# ==============================
ndvi_min <- global(ndvi, "min", na.rm = TRUE)[1,1]
ndvi_max <- global(ndvi, "max", na.rm = TRUE)[1,1]

ndvi_norm <- (ndvi - ndvi_min) / (ndvi_max - ndvi_min)
ndvi_norm <- clamp(ndvi_norm, 0, 1)


# ==============================
# 6. COEFICIENTE DE CULTIVO (Kc)
# ==============================
# Rango típico: 0.15 – 1.05
Kc <- 0.15 + ndvi_norm * (1.05 - 0.15)


# ==============================
# 7. ETR AJUSTADA POR NDVI
# ==============================
ETR_final <- ETR_Turc * Kc

# Límite físico: ETR ≤ Precipitación (pixel a pixel)
ETR_final <- pmin(ETR_final, prec)


# ==============================
# 8. GUARDAR RÁSTER FINAL
# ==============================
writeRaster(
  ETR_final,
  "ETR_2025_Turc_NDVI.tif",
  overwrite = TRUE
)


# ==============================
# 9. VISUALIZACIÓN ESPACIAL
# ==============================
plot(ETR_final,
     main = "Evapotranspiración Real (Turc + NDVI) [mm/año]")

ETR_lowres <- aggregate(ETR_final, fact = 2)

mapview(
  ETR_lowres,
  col.regions = hcl.colors(20, "YlGnBu", rev = TRUE),
  alpha.regions = 0.9,
  legend = TRUE
)


# ==============================
# 10. PREPARACIÓN DE DATOS TABULARES
# ==============================
Precip <- resample(prec, ETR_final)
Temp   <- resample(temp, ETR_final)
NDVI   <- resample(ndvi_norm, ETR_final)

df <- data.frame(
  ETR    = values(ETR_final),
  Precip = values(Precip),
  NDVI   = values(NDVI),
  Temp   = values(Temp)
) %>% na.omit()


# ==============================
# 11. MUESTREO PARA GRÁFICOS
# ==============================
set.seed(123)
df_samp <- df[sample(nrow(df), min(50000, nrow(df))), ]


# ==============================
# 12. MODELOS ESTADÍSTICOS
# ==============================
mod1 <- lm(ETR ~ Precip, data = df)
mod2 <- lm(ETR ~ Precip + NDVI + Temp, data = df)

summary(mod1)
summary(mod2)


# ==============================
# 13. MÉTRICAS DE DESEMPEÑO
# ==============================
pred1 <- predict(mod1, df)
pred2 <- predict(mod2, df)

metrics <- data.frame(
  Modelo = c("ETR ~ Precip",
             "ETR ~ Precip + NDVI + Temp"),
  R2 = c(summary(mod1)$r.squared,
         summary(mod2)$r.squared),
  RMSE = c(
    sqrt(mean((df$ETR - pred1)^2)),
    sqrt(mean((df$ETR - pred2)^2))
  ),
  MAE = c(
    mean(abs(df$ETR - pred1)),
    mean(abs(df$ETR - pred2))
  )
)

write.csv(metrics, "metrics_ETR_models.csv", row.names = FALSE)


# ==============================
# 14. VALIDACIÓN CRUZADA (10-FOLD)
# ==============================
ctrl <- trainControl(method = "cv", number = 10)

cv1 <- train(ETR ~ Precip, data = df, method = "lm", trControl = ctrl)
cv2 <- train(ETR ~ Precip + NDVI + Temp, data = df, method = "lm", trControl = ctrl)

print(cv1)
print(cv2)


# ==============================
# 15. GRÁFICOS ESTADÍSTICOS
# ==============================
ggplot(df, aes(Precip, ETR)) +
  geom_hex(bins = 80) +
  geom_smooth(method = "lm", color = "yellow") +
  scale_fill_viridis_c() +
  theme_minimal() +
  labs(title = "ETR vs Precipitación",
       x = "Precipitación (mm/año)",
       y = "ETR (mm/año)")

ggplot(df_samp, aes(ETR, predict(mod2, df_samp))) +
  geom_point(alpha = 0.3) +
  geom_abline(slope = 1, intercept = 0,
              linetype = "dashed", color = "red") +
  theme_minimal() +
  labs(title = "ETR observado vs predicho",
       x = "ETR observado",
       y = "ETR predicho")


# ==============================
# 16. RESIDUALES ESPACIALES
# ==============================
residuals_r <- ETR_final
values(residuals_r) <- NA
values(residuals_r)[!is.na(values(ETR_final))] <- df$ETR - pred2

writeRaster(residuals_r, "residuals_ETR_model2.tif", overwrite = TRUE)

plot(residuals_r,
     main = "Residuales del modelo multivariado")
