# Лабораторная работа №3 — текстурирование

Проект основан на рабочей версии лабораторной №2. Сохранены цилиндр, камера, управление WASD, мышью и ImGui, ambient light, directional light и освещение Blinn–Phong.

## Что реализовано

- Одна текстура альбедо загружается из `textures/cylinder.png` с помощью `stb_image`.
- Декодированное изображение переводится в RGBA и копируется из staging-буфера в изображение Vulkan в памяти GPU.
- Создаются `VkImageView` и `VkSampler`; дескриптор `VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER` передаёт их fragment shader.
- Вершина содержит позицию, нормаль и UV-координаты. Для боковой поверхности цилиндра UV создаются по углу и высоте; для крышек используются планарные координаты.
- Для шва боковой текстуры продублированы вершины на границе U=0/U=1, чтобы текстура не растягивалась через весь цилиндр.
- Fragment shader берёт RGB альбедо из `texture(albedoTexture, textureCoordinate)` и использует этот цвет в ambient и diffuse составляющих Blinn–Phong. Specular цвет и shininess остаются параметрами материала.
- Вершинный и индексный буферы создаются в device-local памяти. Данные сначала загружаются в staging-буферы, затем копируются GPU-командами.
- Свойства модели находятся в одном динамическом uniform buffer. Размер шага структуры выравнивается по `minUniformBufferOffsetAlignment`; динамическое смещение передаётся в `vkCmdBindDescriptorSets`.
- Один набор дескрипторов содержит dynamic uniform buffer и пару image-sampler. Поскольку в базовом задании рисуется один объект, динамическое смещение сейчас равно нулю.

## Сборка в Windows / PowerShell

```powershell
cmake --preset debug
cmake --build build-debug --parallel
.\build-debug\vulkan-starter-app.exe
```

Запускайте программу из корня проекта: пути к SPIR-V и текстуре заданы относительно текущей рабочей папки. Файл `textures/cylinder.png` должен оставаться на своём месте.

CMake дополнительно загружает репозиторий `stb` в каталог `_deps`, чтобы получить `stb_image.h`. При первой конфигурации CMake нужен доступ к GitHub. Остальные зависимости GLFW, vk-bootstrap, Vulkan Memory Allocator и ImGui уже загружаются через FetchContent в исходной конфигурации проекта.

## Управление

- WASD — движение камеры.
- Space / Left Ctrl — вверх / вниз.
- Left Shift — ускоренное движение.
- Зажать левую кнопку мыши и перемещать мышь — вращение камеры.
- ImGui — положение, поворот и FOV камеры; включение/выключение ambient и directional света; параметры света и specular материала.
