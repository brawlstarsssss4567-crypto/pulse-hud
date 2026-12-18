# Pulse: Black Hole

**Pulse: Black Hole** — масштабируемая Android-платформа для мониторинга устройства, игровых профилей, системного HUD, производительности, графических исследований, AI-агентов, автоматизации, аналитики и безопасной экосистемы расширений.

## Текущее состояние

Работа ведётся в ветке `pulse-black-hole-foundation`; `main` не изменяется. Аудированная исходная база — **Astra 3.2**, Capacitor 6 / WebView с Java Android bridge, native overlay service, performance profiles, ADPF-интеграцией и существующим permission/consent center. Это миграционный фундамент, а не конечная архитектура: целевая платформа — Kotlin + Jetpack Compose, с C++/Vulkan для графических модулей, где устройство и интеграция это поддерживают.

### Реализованные срезы Black Hole Core

- Сохранён существующий Astra 3.2 центр согласий и разрешений — вместо добавления конкурирующей системы.
- Добавлен `CapabilityRegistry`: единый типизированный контракт метрик с идентификатором, значением, единицей измерения, источником, временем измерения и уровнем достоверности.
- Добавлен `telemetry-contract`: нормализация данных Android/WebView в общую телеметрию для HUD, Gaming Engine, Analytics и AI.
- Экран доступности показывает статусы **REAL**, **ESTIMATED**, **EXPERIMENTAL** и **UNAVAILABLE**, с источником измерения.
- FPS WebView явно отделён от FPS внешней игры. GPU load, CPU/GPU temperature и FPS чужой игры остаются unavailable, если нет реального поддерживаемого источника.
- Добавлен privacy-safe **Device Profile**: производитель/модель, версия Android/API, ABI, число CPU-ядер, память, разрешение и частота обновления экрана, OpenGL ES и объявленные Android Vulkan capabilities.
- Device Profile использует существующее согласие на телеметрию. Серийные номера, IMEI и уникальные аппаратные идентификаторы не собираются.
- Vulkan feature flags отражают декларации Android PackageManager; они не являются полным GPU-бенчмарком или гарантией поддержки любой графической функции.

### Проверки текущего локального среза

- `npm test`: **24 passed, 0 failed**.
- `node --check` пройден для новых и изменённых JS-модулей.
- Core v3 patch применён к чистому снимку CI без конфликтов.
- Повторная GitHub Actions проверка v3 и Android debug APK build ожидают завершения; физическое тестирование на устройстве остаётся отдельным обязательным шагом.

## Принципы разработки

1. Реальное поведение важнее экранов и переключателей: функция либо подтверждённо работает, либо явно обозначается как недоступная/экспериментальная.
2. Android и OEM ограничения не обходятся выдуманными метриками или обещаниями разгона CPU/GPU.
3. Все AI и автоматические действия проходят через политику разрешений и согласия.
4. Модули используют версионированные контракты; сторонние расширения получают только заявленные минимальные права.
5. Изменения вносятся небольшими проверяемыми этапами в отдельной ветке, с тестами и сборкой.

## Архитектура и план

- [Архитектура платформы](docs/PULSE-BLACK-HOLE-ARCHITECTURE.md).
- [Этапы разработки](docs/PULSE-BLACK-HOLE-ROADMAP.md).
- [Статус реализации](docs/PULSE-BLACK-HOLE-IMPLEMENTATION-STATUS.md).
- [План Core telemetry и Device Profile slice](docs/superpowers/plans/2026-12-18-pulse-core-permission-center.md).

## Локальная проверка

Требуется Node.js 18+:

```bash
npm install
npm test
npm run serve
```

Для Android APK дополнительно нужны Android SDK, Build Tools и JDK 17:

```bash
npm run android:debug
```

APK создаётся в `dist/PULSE-HUD-debug.apk`. CI workflow восстанавливает Astra 3.2 migration baseline, применяет Core patch, запускает тесты и собирает debug APK.
