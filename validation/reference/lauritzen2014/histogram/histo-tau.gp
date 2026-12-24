#set terminal pdf enhanced color "'Verdana,bold,20'"
set terminal postscript eps enhanced color  "'Verdana,bold,14'"
#set terminal postscript eps enhanced color "'Verdana,bold,20'"
set out "histo-tau.eps"

set size 2.1,1.0
set multiplot #layout 3,2

set boxwidth 0.75 absolute
set style fill solid 1.00 border -1
set style data histogram
set style histogram cluster gap 1
#set xtics 1000 nomirror
set xtics nomirror rotate by -30 font ",20"
#set xtics nomirror rotate by -30
#set ytics 1 nomirror
set mxtics 2
set grid
#set mytics 2
#set ytics 10
set yrange [0.4:1.1]
set xlabel " "


##set xlabel "scheme"
set title "{/Symbol t} for which l_f {/Symbol \273} 80 at resolution {/Symbol \104}{/Symbol \154} {/Symbol \273} 1.5{/Symbol \260}" font "Helvetica,32"


set size 2.0,0.9
set origin 0.05,0.1


set key outside horizontal font ",20"
#set key left
set ylabel "{/Symbol t} for which l_f {/Symbol \273} 80" font ",20"
#set ylabel "" font "Helvetica,30"
plot 'all.txt' using ($79) t "un",'' using ($80):xtic(2) t "sp",\
'' using  ($0-0.161):((1.075)):79 w labels right rotate by 90 offset 0,0.5  t '',\
'' using  ($0+0.17):((1.075)):80 w labels right rotate by 90 offset 0,0.5  t ''




#plot 'data' using 3 t "Server", '' using 4 t "Client", '' using 5:xtic(1) t "Network"
#set nomultiplot
#pause -1 "Hit any key to continue"
