
document.addEventListener("DOMContentLoaded", function () {

    const navigation = document.querySelectorAll(
        ".topbar, .top-nav"
    );

    if (!navigation.length) return;

    let previousScrollPosition = window.scrollY;

    window.addEventListener("scroll", function () {

        const currentScrollPosition = window.scrollY;

        if (currentScrollPosition <= 50) {
            navigation.forEach(nav =>
                nav.classList.remove("nav-hidden")
            );
        }
        else if (currentScrollPosition > previousScrollPosition + 3) {
            navigation.forEach(nav =>
                nav.classList.add("nav-hidden")
            );
        }
        else if (currentScrollPosition < previousScrollPosition - 3) {
            navigation.forEach(nav =>
                nav.classList.remove("nav-hidden")
            );
        }

        previousScrollPosition = currentScrollPosition;

    }, { passive: true });

});
