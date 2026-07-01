document.addEventListener("DOMContentLoaded", function () {

    const strokeDashArray = 339.292;
    let strokeDashOffset = 339.292;
    let vialCount = 0;
    let percentNumber = 0;
    let running = true;

    //connect to the socket server.
    const socket = io.connect('http://' + document.domain + ':' + location.port + '/socket');

    let idx = 0;

    socket.on('connect', function () {
        console.log("We are connected!")
    });
    //receive details from server
    socket.on('cell_number', function (msg) {
        console.log("Received number is: " + msg.count);
        console.log("Vials: " + msg.vials);
        console.log(msg);

        // Check if the testing element log exists
        if (document.getElementById('log')) {
            document.getElementById('log').innerHTML = msg.count;
        }

        // msg.count = ['A1','A2','A3']
        if (msg.count == 'cancel' || msg.count == 'close') {
            let well = document.getElementById('well-container')
            let completed = document.getElementById('completed')
            running = false
            document.getElementById('cancel').classList.add('display-none')
            document.getElementById('form-container').classList.add('display-none')
            document.getElementById('display-container').classList.add('display-none')
            document.getElementById('card1').classList.add('display-none')
            document.getElementById('card2').classList.add('display-none')
            document.getElementById('card3').classList.add('display-none')
            well.classList.add('display-none')
            completed.classList.remove('display-none')
            completed.classList.add('completed')
        }

        if (msg.strokeDashOffset > 0 && document.getElementById('progress-value')) {
            document.getElementById('progress-value').style['stroke-dashoffset'] = msg.strokeDashOffset;
        }

        if (msg.count.length > 0 && (msg.count != 'cancel') && running) {
            idx = msg.count.length - 1;
            percentNumber = msg.count.length / msg.vials * 100;
            document.getElementById('percent-number')
                .innerText = percentNumber
                .toFixed(0)
                .toString() + '%';
            let cell = document.getElementById(msg.count[idx]);
            if (!cell.classList.contains('filled')) {
                cell.classList.add("filled")
            } else {
                idx = 0;
                msg.count = ''
            }
        }
    });

    //Update Images
    setInterval(function () {
        if (document.getElementById('display')) {
            let display_img = document.getElementById('display')
            display_img.setAttribute('src', '/static/img/display.jpg?' + +new Date())
        }
    }, 200);

    setInterval(function () {
        if (document.getElementById("cancel")) {
            if (!document.getElementById("cancel").classList.contains('listener')) {
                let cancelButton = document.getElementById("cancel")
                cancelButton.classList.add('listener')
                cancelButton.addEventListener("click", function (e) {
                    e.preventDefault();
                    socket.emit('cell_number', {count: 'cancel'});
                });
            }
        }
    }, 200);
});
